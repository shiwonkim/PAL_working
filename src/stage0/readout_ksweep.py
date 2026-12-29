"""Stage 0b §15.4 — separate K from coordinate-transform (text-only).

"K=512 좌표에 내용 부족" was confounded: K=1792 bridge (52.8%) ≈ K=512 ckpt readout
(53.3%). Here, no retraining — fit r -> h^12 ridge readouts varying K and ψ to see
whether raising K actually helps (K cause) or the coordinate transform (cosine/
whiten) is the bottleneck.

(1) K sweep: token anchors (Stage0 fps pool), K in {256,512,896,1792},
    ψ in {wip, wcos, cos}. Baseline: raw h23->h12 affine (§3f, noun 81%).
(2) loss location in bl_raw ckpt: ridge from {raw h23, after feature_transform,
    after anchor-sim r} + an inner-product variant of r.

Metrics: holdout R², noun%, BLEU4, mm→partner. dev 50.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.readout_ksweep
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from src.stage0.affine_bridge import collect_pairs, ridge_fit
from src.stage0.anchors import collect_pool_full, fit_stats
from src.stage0.ckpt_readout import CKPTS, ckpt_r
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import (
    DEVICE, _scale_vecs, build_prompt_ids, dev_captions, gate_c_norms, gen_metrics,
)
from src.utils.checkpoint import load_alignment_layer

S_HI, SP, T_INJ = 23, 12, 3
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
MASKF = CACHE.replace(".npy", "_mask.npy")


def psi_coords(mode, z, A, mu, W):
    """mode in {wip, wcos, cos}. z (N,D), A (K,D). -> (N,K)."""
    if mode == "cos":
        return F.normalize(z, -1) @ F.normalize(A, -1).T
    zc, Ac = (z - mu) @ W.T, (A - mu) @ W.T
    if mode == "wcos":
        return F.normalize(zc, -1) @ F.normalize(Ac, -1).T
    return zc @ Ac.T  # wip


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train_caps", type=int, default=3000)
    p.add_argument("--n_eval", type=int, default=50)
    args = p.parse_args()

    model, tok = load_qwen_lm(DEVICE)
    caps = dev_captions(tok, args.n_eval)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    all_caps = df.groupby("image_path")["captions"].first().tolist()
    train_caps = [c for c in all_caps if c not in set(caps)][: args.n_train_caps]
    _, _, table = gate_c_norms(model, tok, caps)
    m = {L: table[L]["mean_pos>=1"] for L in table}

    # train (h23,h12) pairs + eval states/prompts
    pairs = collect_pairs(model, tok, train_caps, [S_HI, SP])
    X23, Y12 = pairs[S_HI], pairs[SP]
    Ntr = X23.shape[0]
    perm = torch.randperm(Ntr, generator=torch.Generator(device=DEVICE).manual_seed(0), device=DEVICE)
    tr, ho = perm[:int(0.9*Ntr)], perm[int(0.9*Ntr):]
    held, held_g, h23e = [], [], []
    for c in caps:
        ids = tok(c, return_tensors="pt").to(DEVICE)["input_ids"]
        _, hs = forward_capture(model, ids, torch.ones_like(ids))
        h23e.append(hs[S_HI][0, 1:, :].float())
        n = ids.shape[1]-1
        pids, start = build_prompt_ids(tok, n)
        held.append((c, pids, start, n)); held_g.append((c, pids, start, n))
    g2 = torch.Generator().manual_seed(1)
    partner = [(i+1+int(torch.randint(len(caps)-1,(1,),generator=g2)))%len(caps) for i in range(len(caps))]

    def fit_eval(Xtr_r, Xeval_r, label):
        best = (None, -1e9, None, None)
        for lam in [1e1, 1e2, 1e3, 1e4]:
            M, b = ridge_fit(Xtr_r[tr], Y12[tr], lam)
            pr = Xtr_r[ho] @ M + b
            r2 = (1-((Y12[ho]-pr)**2).sum()/((Y12[ho]-Y12[ho].mean(0))**2).sum()).item()
            if r2 == r2 and r2 > best[1]: best = (lam, r2, M, b)  # skip NaN
        lam, r2, M, b = best
        if M is None:  # all lambdas failed (ill-conditioned, e.g. wcos K<D)
            print(f"  {label:28s} ill-conditioned (no stable ridge) — skip")
            return
        def vfn(i, n_override=None):
            v = _scale_vecs(Xeval_r[i] @ M + b, "norm", m[T_INJ], m[SP])
            return v[:n_override] if n_override else v
        vfn.T = T_INJ
        gm = gen_metrics(model, tok, held_g, vfn, partner=partner)
        print(f"  {label:28s} R²={r2:.3f} noun={gm['noun%']:5.1f} BLEU={gm['bleu4']:.3f} "
              f"mm→p={gm['mm_partner%']:5.1f}")

    # token anchor pool (Stage0 fps) for the K sweep
    pool = collect_pool_full(model, tok, train_caps[:2000], S_HI, norm_drop=0.005, balance_cap=200)
    mu23, W23, _ = fit_stats(pool["states"])
    gA = torch.Generator(device=DEVICE).manual_seed(42)
    order = torch.randperm(pool["states"].shape[0], generator=gA, device=DEVICE)

    print("=== §15.4(1) K sweep (token fps anchors, ridge r->h12) ===")
    print("  baseline: raw h23->h12 affine = §3f noun 81.0")
    for mode in ["wip", "wcos", "cos"]:
        for K in [256, 512, 896, 1792]:
            A = pool["states"][order[:K]]
            r_tr = psi_coords(mode, X23, A, mu23, W23)
            r_ev = [psi_coords(mode, h, A, mu23, W23) for h in h23e]
            fit_eval(r_tr, r_ev, f"{mode} K={K}")

    print("\n=== §15.4(2) loss location in bl_raw ckpt ===")
    c = torch.load(CKPTS["bl_raw"], map_location="cpu", weights_only=False)
    at = load_alignment_layer(c["alignment_text"], "text", DEVICE).eval()
    # raw h23
    fit_eval(X23, h23e, "raw h23 (§3f)")
    # after feature_transform (bl_raw has none -> same as raw; still report)
    ft_tr = at._apply_feature_transform(X23)
    ft_ev = [at._apply_feature_transform(h) for h in h23e]
    fit_eval(ft_tr, ft_ev, "after feature_transform")
    # after anchor-sim r (ckpt cosine)
    r_tr = ckpt_r(at, X23); r_ev = [ckpt_r(at, h) for h in h23e]
    fit_eval(r_tr, r_ev, "after anchor-sim r (§3g)")
    # inner-product variant (no normalize), same ckpt anchors
    ip_tr = at._apply_feature_transform(X23) @ at.anchors.float().T
    ip_ev = [at._apply_feature_transform(h) @ at.anchors.float().T for h in h23e]
    fit_eval(ip_tr, ip_ev, "anchor inner-product (no norm)")


if __name__ == "__main__":
    main()
