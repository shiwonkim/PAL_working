"""Stage 0b §14.2 / §14.3 — read a REAL alignment checkpoint's K=512 relative coords.

So far §13/§14.0 used raw h23. Here we first pass h23 through the checkpoint's own
relative transform (ψ_ckpt = feature_transform + cosine-to-anchors, the token-level
sim BEFORE ASP pooling), giving r ∈ R^K, then try to read it back into a low layer
S' and inject at T=3. This joins the fixtext alignment workstream (K=512) to the
prompt-transfer readout.

  §14.2 inject_ckpt_pinv_affine : r --pinv--> ĥ23 --affine f(§13.3)--> S' --inject
  §14.3 inject_ckpt_readout     : r --ridge g(r)=rG+c--> S' directly --inject

Three checkpoints (§14.1): bl_raw (3.46, learned anchors), tf_whiten_cap (5.37),
tf_whiten_fps (5.57). Metrics: generation (noun/BLEU/exact/mm→partner) 1순위.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.ckpt_readout
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from src.stage0.affine_bridge import collect_pairs, ridge_fit
from src.stage0.anchors import fit_stats
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import (
    DEVICE, _scale_vecs, build_prompt, build_prompt_ids, caption_nll,
    dev_captions, gate_c_norms, gen_metrics,
)
from src.stage0.psi import Psi
from src.utils.checkpoint import load_alignment_layer

S_HI, T_INJ = 23, 3
S_LO = [12, 6]
CKPTS = {
    "bl_raw": "results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m-"
              "qwen25_token_k512_seed42/(23, 23)_nan_seed42/checkpoints/checkpoint-epoch321.pth",
    "tf_whiten_cap": "results/fixtext_ckpts/token_k512_fixtext_whiten_seed42.pth",
    "tf_whiten_fps": "results/fixtext_ckpts/token_k512_fixtext_whiten_tok_fps_seed42.pth",
}
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"


def ckpt_r(at, h):
    """Checkpoint's token-level relative coords for h (N, D), BEFORE ASP pooling:
    feature_transform -> cosine-to-anchors (matches pal.py forward sim). (N, K)."""
    z = at._apply_feature_transform(h.to(at.anchors.dtype))
    if getattr(at, "anchor_similarity", "cosine") == "ip":
        return z @ at.anchors.T
    return F.normalize(z, dim=-1) @ F.normalize(at.anchors, dim=-1).T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train_caps", type=int, default=3000)
    p.add_argument("--n_eval", type=int, default=50)
    p.add_argument("--sp", type=int, default=12, choices=[12, 6])
    args = p.parse_args()
    Sp = args.sp

    model, tok = load_qwen_lm(DEVICE)
    caps = dev_captions(tok, args.n_eval)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    all_caps = df.groupby("image_path")["captions"].first().tolist()
    train_caps = [c for c in all_caps if c not in set(caps)][: args.n_train_caps]

    _, _, table = gate_c_norms(model, tok, caps)
    m = {L: table[L]["mean_pos>=1"] for L in table}

    # train pairs (h23, h^S') + eval states
    pairs = collect_pairs(model, tok, train_caps, [S_HI, Sp])
    held, held_g = [], []
    for c in caps:
        ids = tok(c, return_tensors="pt").to(DEVICE)["input_ids"]
        _, hs = forward_capture(model, ids, torch.ones_like(ids))
        h23, hsp = hs[S_HI][0, 1:, :].float(), hs[Sp][0, 1:, :].float()
        n = ids.shape[1] - 1
        pids, start = build_prompt_ids(tok, n)
        held.append((c, h23, hsp, pids, start, n))
        held_g.append((c, pids, start, n))
    base_none = [caption_nll(model, tok, pids, c) for (c, _, _, pids, start, n) in held]
    base_text = [caption_nll(model, tok, build_prompt(tok, None, caption_in_slot=True, caption=c), c)
                 for (c, _, _, pids, start, n) in held]

    def nscore(nlls):
        return sum((base_none[i] - nlls[i]) / (base_none[i] - base_text[i] + 1e-6)
                   for i in range(len(nlls))) / len(nlls)

    g2 = torch.Generator().manual_seed(1)
    partner = [(i + 1 + int(torch.randint(len(caps) - 1, (1,), generator=g2))) % len(caps)
               for i in range(len(caps))]

    # affine f: h23 -> h^S' (shared across §14.2, = §13.3), ridge
    X, Y = pairs[S_HI], pairs[Sp]
    N = X.shape[0]
    gperm = torch.randperm(N, generator=torch.Generator(device=DEVICE).manual_seed(0), device=DEVICE)
    tr, ho = gperm[: int(0.9 * N)], gperm[int(0.9 * N):]

    def fit_best(Xin, Yt):
        best = (None, -1e9)
        for lam in [1e1, 1e2, 1e3, 1e4]:
            M, b = ridge_fit(Xin[tr], Yt[tr], lam)
            pred = Xin[ho] @ M + b
            r2 = (1 - ((Yt[ho] - pred) ** 2).sum() / ((Yt[ho] - Yt[ho].mean(0)) ** 2).sum()).item()
            if r2 > best[1]:
                best = (lam, r2)
        M, b = ridge_fit(Xin[tr], Yt[tr], best[0])
        return M, b, best[1]
    Mf, bf, r2f = fit_best(X, Y)  # §14.2 affine on true h23

    print(f"S'={Sp} T={T_INJ} | train={N} tok | affine(h23->hS') R²={r2f:.3f}")
    print(f"\n{'ckpt':16s} {'method':22s} {'noun%':>6} {'BLEU4':>6} {'exact%':>7} "
          f"{'mm→p%':>6} {'nscore':>7}")

    # direct S' / S23 baselines (ckpt-independent)
    def mkfn(T, vec):
        def f(i, n_override=None):
            v = vec(i); return v[:n_override] if n_override else v
        f.T = T; return f
    dvec = lambda i: _scale_vecs(held[i][2], "norm", m[T_INJ], m[Sp])
    gd = gen_metrics(model, tok, held_g, mkfn(T_INJ, dvec), partner=partner)
    nd = nscore([caption_nll(model, tok, held[i][3], held[i][0], T=T_INJ,
                 inject=dvec(i), start=held[i][4]) for i in range(len(held))])
    print(f"{'—':16s} {'direct S’(상한)':22s} {gd['noun%']:>6.1f} {gd['bleu4']:>6.3f} "
          f"{gd['exact%']:>7.1f} {gd['mm_partner%']:>6.1f} {nd:>7.3f}")

    out = {}
    for name, path in CKPTS.items():
        c = torch.load(path, map_location="cpu", weights_only=False)
        at = load_alignment_layer(c["alignment_text"], "text", DEVICE).eval()
        psi_wip = Psi("wip", at.anchors.float(), *fit_stats(pairs[S_HI]))  # for pinv path

        # precompute r for train + eval (ckpt's own transform)
        r_tr = ckpt_r(at, pairs[S_HI])                       # (N, K)
        r_eval = [ckpt_r(at, held[i][1]) for i in range(len(held))]

        # §14.3: ridge g(r) -> h^S' directly
        Mg, bg, r2g = fit_best(r_tr, Y)

        # §14.2: r --pinv(ckpt anchors, wip)--> ĥ23 --affine f--> S'
        def v142(i):
            r = r_eval[i]
            zhat = psi_wip.decode(r)            # ĥ23 (wip pinv)
            fz = zhat @ Mf + bf                 # -> S'
            return _scale_vecs(fz, "norm", m[T_INJ], m[Sp])
        # §14.3: g(r) directly
        def v143(i):
            fz = r_eval[i] @ Mg + bg
            return _scale_vecs(fz, "norm", m[T_INJ], m[Sp])

        for tag, vf, extra in [("§14.2 pinv+affine", v142, ""),
                               ("§14.3 readout g", v143, f"R²={r2g:.3f}")]:
            gm = gen_metrics(model, tok, held_g, mkfn(T_INJ, vf), partner=partner)
            ns = nscore([caption_nll(model, tok, held[i][3], held[i][0], T=T_INJ,
                         inject=vf(i), start=held[i][4]) for i in range(len(held))])
            out[f"{name}|{tag}"] = dict(gm, nscore=ns, extra=extra)
            print(f"{name:16s} {tag:22s} {gm['noun%']:>6.1f} {gm['bleu4']:>6.3f} "
                  f"{gm['exact%']:>7.1f} {gm['mm_partner%']:>6.1f} {ns:>7.3f}  {extra}")
    json.dump(out, open(f"scratch_eval/ckpt_readout_sp{Sp}.json", "w"), indent=1)
    print(f"\nsaved scratch_eval/ckpt_readout_sp{Sp}.json")


if __name__ == "__main__":
    main()
