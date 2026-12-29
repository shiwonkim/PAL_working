"""Stage 0b §13.2 — anchor bridge (inject_bridge). TEXT round-trip only, no image.

Question: encode a layer-S hidden state into relative coords over layer-S anchors
A^S, then DECODE with the SAME tokens' layer-S' anchors A^S' (S' < S) — does the
result read like an S' state? Tests whether relative coords are layer-portable:
  ψ(h^S, A^S) ≈ ψ(h^S', A^S')   (S=23 alignment layer -> S'=12/6 injectable layer)

Pipeline (all text, h^S is a real caption state — this is the UPPER BOUND; image
r would add alignment error):
  r = Psi(wip, A^S, μ^S, W^S).encode(h^S)     # layer-S relative coords
  ẑ = Psi(wip, A^S', μ^S', W^S').decode(r)     # back into layer-S' space
  inject ẑ at T=3, measure caption-PPL / generation.

Paired anchors: the SAME K pool tokens (caption_id, position) give A^S and A^S'
(row-aligned). Per-layer μ/W fit on that layer's token pool.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.anchor_bridge
"""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

from src.stage0.anchors import fit_stats
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import (
    DEVICE, PLACEHOLDER, _norm_caption, _scale_vecs, build_prompt, build_prompt_ids,
    caption_nll, dev_captions, gate_c_norms, greedy_inject,
)
from src.stage0.psi import Psi

CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
MASK = CACHE.replace(".npy", "_mask.npy")
S_HI = 23
S_LO = [12, 6]
KS = [1792, 512]


@torch.no_grad()
def paired_anchors(model, tok, pool_caps, layers, K, seed=42, device=DEVICE):
    """Memory-light: one forward per batch, immediately gather valid-token states
    for all layers into flat lists; then subsample K row-aligned."""
    buf = {L: [] for L in layers}
    for ci in range(0, len(pool_caps), 64):
        enc = tok(pool_caps[ci:ci + 64], return_tensors="pt", padding=True).to(device)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        amask = enc["attention_mask"].bool().clone()
        amask[:, 0] = False  # drop pos0
        for L in layers:
            buf[L].append(hs[L].float()[amask])  # (n_valid_in_batch, D), same order across L
    pool = {L: torch.cat(buf[L], 0) for L in layers}  # {L: (N, D)} row-aligned
    N = pool[layers[0]].shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randperm(N, generator=g, device=device)[:K]
    return {L: pool[L][idx].contiguous() for L in layers}, pool


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_pool_caps", type=int, default=2000)
    p.add_argument("--mode", default="wip", choices=["wip", "w_cos"])
    p.add_argument("--n_eval", type=int, default=50)
    args = p.parse_args()

    model, tok = load_qwen_lm(DEVICE)
    caps = dev_captions(tok, args.n_eval)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    pool_caps = df.groupby("image_path")["captions"].first().tolist()[: args.n_pool_caps]

    layers = sorted(set([S_HI] + S_LO))
    _, _, table = gate_c_norms(model, tok, caps)
    m = {L: table[L]["mean_pos>=1"] for L in table}

    # paired anchor pools (max K once; subsample per K) + per-layer stats
    anc_all, pool_all = paired_anchors(model, tok, pool_caps, layers, max(KS))
    stats = {L: fit_stats(pool_all[L]) for L in layers}  # (mu, W, W_inv)

    # held-out eval caption layer-S_HI states (position>=1) + prompt ids
    held = []
    for c in caps:
        ids = tok(c, return_tensors="pt").to(DEVICE)["input_ids"]
        _, hs = forward_capture(model, ids, torch.ones_like(ids))
        h = {L: hs[L][0, 1:, :].float() for L in layers}
        n = ids.shape[1] - 1
        pids, start = build_prompt_ids(tok, n)
        held.append((c, h, n, pids, start))

    # baselines: none / text (no inject) + direct S' / direct S_HI injection
    base_none, base_text = [], []
    for (c, h, n, pids, start) in held:
        base_none.append(caption_nll(model, tok, pids, c))
        base_text.append(caption_nll(model, tok,
            build_prompt(tok, None, caption_in_slot=True, caption=c), c))

    def norm_score(nll_list):
        return sum((base_none[i] - nll_list[i]) / (base_none[i] - base_text[i] + 1e-6)
                   for i in range(len(nll_list))) / len(nll_list)

    T_INJ, SCALE = 3, "norm"
    print(f"mode={args.mode} T={T_INJ} scale={SCALE} | pool_caps={len(pool_caps)} eval={len(caps)}")
    print(f"\n{'method':18s} " + "  ".join(f"S'={s}" for s in S_LO))

    # direct injection baselines (inject real h^{S'} / h^{S_HI} at T, scaled)
    def direct(S):
        nlls = []
        for (c, h, n, pids, start) in held:
            v = _scale_vecs(h[S], SCALE, m[T_INJ], m[S])
            nlls.append(caption_nll(model, tok, pids, c, T=T_INJ, inject=v, start=start))
        return norm_score(nlls)
    direct_lo = {S: direct(S) for S in S_LO}
    direct_hi = direct(S_HI)
    print(f"{'direct S’ (상한)':18s} " + "  ".join(f"{direct_lo[s]:6.3f}" for s in S_LO))
    print(f"{'direct S23 (하한)':18s} " + f"{direct_hi:6.3f} (층 불문)")

    # bridge: encode at S_HI, decode at S', for each K
    rows_out = {}
    for K in KS:
        g = torch.Generator(device=DEVICE).manual_seed(42)
        sub = torch.randperm(max(KS), generator=g, device=DEVICE)[:K]
        psi_hi = Psi(args.mode, anc_all[S_HI][sub], *stats[S_HI])
        for S in S_LO:
            psi_lo = Psi(args.mode, anc_all[S][sub], *stats[S])
            nlls, cos_zs, cos_rr = [], [], []
            for (c, h, n, pids, start) in held:
                r, pn = psi_hi.encode(h[S_HI])            # (n, K)
                zhat = psi_lo.decode(r, norm="mean", pre_norm=pn,
                                     mean_norm=None) if args.mode == "w_cos" \
                       else psi_lo.decode(r)
                v = _scale_vecs(zhat, SCALE, m[T_INJ], m[S])
                nlls.append(caption_nll(model, tok, pids, c, T=T_INJ, inject=v, start=start))
                cos_zs.append(F.cosine_similarity(zhat, h[S], dim=-1).mean().item())
                r_lo, _ = psi_lo.encode(h[S])             # assumption check
                cos_rr.append(F.cosine_similarity(F.normalize(r, dim=-1),
                              F.normalize(r_lo, dim=-1), dim=-1).mean().item())
            rows_out[(K, S)] = {"norm_score": norm_score(nlls),
                                "cos_zhat_hS'": sum(cos_zs) / len(cos_zs),
                                "cos_rr(assumption)": sum(cos_rr) / len(cos_rr)}
        print(f"{'bridge K=' + str(K):18s} " +
              "  ".join(f"{rows_out[(K, s)]['norm_score']:6.3f}" for s in S_LO))
    print("\n=== diagnostics: cos(zhat, h^S') and cos(r23, rS') assumption ===")
    for (K, S), v in rows_out.items():
        cz = v["cos_zhat_hS'"]
        cr = v["cos_rr(assumption)"]
        print("  K=%d S'=%d: cos(zhat,h)=%.3f  cos_rr=%.3f" % (K, S, cz, cr))
    json.dump({f"{k[0]}_{k[1]}": v for k, v in rows_out.items()}
              | {"direct_lo": direct_lo, "direct_hi": direct_hi},
              open("scratch_eval/anchor_bridge.json", "w"), indent=1)
    print("\nsaved scratch_eval/anchor_bridge.json")

    # ---- §14.0 generation metrics (bridge K=1792, best; + direct baselines) ----
    from src.stage0.prompt_transfer import gen_metrics
    held_g = [(c, pids, start, n) for (c, h, n, pids, start) in held]
    hmap = [h for (c, h, n, pids, start) in held]
    g2 = torch.Generator().manual_seed(1)
    partner = [(i + 1 + int(torch.randint(len(caps) - 1, (1,), generator=g2))) % len(caps)
               for i in range(len(caps))]
    Kg = 1792
    g = torch.Generator(device=DEVICE).manual_seed(42)
    sub = torch.randperm(max(KS), generator=g, device=DEVICE)[:Kg]
    psi_hi = Psi(args.mode, anc_all[S_HI][sub], *stats[S_HI])
    print("\n=== §14.0 generation metrics ===")
    print(f"  {'method':20s} {'exact%':>7} {'bleu4':>6} {'noun%':>6} {'first%':>7} {'mm→part%':>9}")

    def make_fn(T, vec_of):
        def f(i, n_override=None):
            v = vec_of(i)
            return v[:n_override] if n_override else v
        f.T = T
        return f

    for S in S_LO:
        psi_lo = Psi(args.mode, anc_all[S][sub], *stats[S])
        def bridge_vec(i, S=S, psi_lo=psi_lo):
            r, pn = psi_hi.encode(hmap[i][S_HI])
            zhat = psi_lo.decode(r)
            return _scale_vecs(zhat, SCALE, m[T_INJ], m[S])
        gm = gen_metrics(model, tok, held_g, make_fn(T_INJ, bridge_vec), partner=partner)
        print(f"  bridge K1792 S'={S:<7d} {gm['exact%']:>7.1f} {gm['bleu4']:>6.3f} "
              f"{gm['noun%']:>6.1f} {gm['first%']:>7.1f} {gm['mm_partner%']:>9.1f}")
        def direct_vec(i, S=S):
            return _scale_vecs(hmap[i][S], SCALE, m[T_INJ], m[S])
        gd = gen_metrics(model, tok, held_g, make_fn(T_INJ, direct_vec), partner=partner)
        print(f"  direct S'={S:<11d} {gd['exact%']:>7.1f} {gd['bleu4']:>6.3f} "
              f"{gd['noun%']:>6.1f} {gd['first%']:>7.1f} {gd['mm_partner%']:>9.1f}")


if __name__ == "__main__":
    main()
