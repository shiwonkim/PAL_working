"""Stage 0b §13.3 — linear (affine) bridge (inject_affine). TEXT round-trip, no image.

Contrast to §13.2 anchor bridge: instead of relative-coordinate portability, fit ONE
linear map f(h) = hM + b from layer-23 to layer-S' states by ridge regression on
text pairs (NO gradient through the LLM). Inject f(h23) at T=3.

  train pairs: caption tokens forwarded alone -> (h23, h^S') at same (cap,pos), pos>=1
  fit: closed-form ridge, lambda picked on 10% holdout
  diag: R^2, cos(f(h23), h^S') on held-out
  inject: f(h23) of eval captions at T=3 (scale raw/norm)

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.affine_bridge
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import (
    DEVICE, _scale_vecs, build_prompt, build_prompt_ids, caption_nll,
    dev_captions, gate_c_norms,
)

CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
S_HI = 23
S_LO = [12, 6]


@torch.no_grad()
def collect_pairs(model, tok, caps, layers, device=DEVICE, cap_lo=6, cap_hi=20):
    """-> {L: (N, D)} row-aligned (h23, h^S') for all valid pos>=1 tokens."""
    buf = {L: [] for L in layers}
    for ci in range(0, len(caps), 64):
        enc = tok(caps[ci:ci + 64], return_tensors="pt", padding=True).to(device)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        am = enc["attention_mask"].bool().clone()
        am[:, 0] = False
        for L in layers:
            buf[L].append(hs[L].float()[am])
    return {L: torch.cat(buf[L], 0) for L in layers}


def ridge_fit(X, Y, lam):
    """f(h)=hM+b, closed form. X (N,D) -> Y (N,D). Returns (M, b)."""
    N, D = X.shape
    Xa = torch.cat([X, torch.ones(N, 1, device=X.device)], dim=1)   # (N, D+1)
    A = Xa.t() @ Xa
    reg = lam * torch.eye(D + 1, device=X.device); reg[-1, -1] = 0.0  # no reg on bias
    rhs = Xa.t() @ Y
    try:
        W = torch.linalg.solve(A + reg, rhs)                         # (D+1, D)
    except torch._C._LinAlgError:                                    # singular -> lstsq
        W = torch.linalg.lstsq(A + reg, rhs).solution
    return W[:-1], W[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train_caps", type=int, default=3000)
    p.add_argument("--n_eval", type=int, default=50)
    args = p.parse_args()

    model, tok = load_qwen_lm(DEVICE)
    caps = dev_captions(tok, args.n_eval)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    all_caps = df.groupby("image_path")["captions"].first().tolist()
    eval_set = set(caps)
    train_caps = [c for c in all_caps if c not in eval_set][: args.n_train_caps]

    layers = [S_HI] + S_LO
    _, _, table = gate_c_norms(model, tok, caps)
    m = {L: table[L]["mean_pos>=1"] for L in table}

    pairs = collect_pairs(model, tok, train_caps, layers)
    N = pairs[S_HI].shape[0]
    print(f"train token pairs: {N} (>= 10*D={10*896}? {N >= 8960})")
    # 10% holdout for lambda + diagnostics
    g = torch.Generator(device=DEVICE).manual_seed(0)
    perm = torch.randperm(N, generator=g, device=DEVICE)
    cut = int(0.9 * N); tr, ho = perm[:cut], perm[cut:]
    X = pairs[S_HI]

    # eval caption states + prompts
    held = []
    for c in caps:
        ids = tok(c, return_tensors="pt").to(DEVICE)["input_ids"]
        _, hs = forward_capture(model, ids, torch.ones_like(ids))
        h = {L: hs[L][0, 1:, :].float() for L in layers}
        pids, start = build_prompt_ids(tok, ids.shape[1] - 1)
        held.append((c, h, pids, start))
    base_none = [caption_nll(model, tok, pids, c) for (c, h, pids, start) in held]
    base_text = [caption_nll(model, tok, build_prompt(tok, None, caption_in_slot=True, caption=c), c)
                 for (c, h, pids, start) in held]

    def norm_score(nlls):
        return sum((base_none[i] - nlls[i]) / (base_none[i] - base_text[i] + 1e-6)
                   for i in range(len(nlls))) / len(nlls)

    def direct(S):
        return norm_score([caption_nll(model, tok, pids, c, T=3,
                           inject=_scale_vecs(h[S], "norm", m[3], m[S]), start=start)
                           for (c, h, pids, start) in held])

    T_INJ = 3
    print(f"T={T_INJ} scale=norm | train_caps={len(train_caps)} eval={len(caps)}")
    print(f"\n{'method':20s} " + "  ".join(f"S'={s}" for s in S_LO))
    direct_lo = {S: direct(S) for S in S_LO}
    print(f"{'direct S’ (상한)':20s} " + "  ".join(f"{direct_lo[s]:6.3f}" for s in S_LO))
    print(f"{'direct S23 (하한)':20s} " + f"{direct(S_HI):6.3f}")

    out = {}
    maps = {}
    for S in S_LO:
        Y = pairs[S]
        # pick lambda on holdout R^2
        best = (None, -1e9)
        for lam in [1e1, 1e2, 1e3, 1e4]:
            M, b = ridge_fit(X[tr], Y[tr], lam)
            pred = X[ho] @ M + b
            ss_res = ((Y[ho] - pred) ** 2).sum()
            ss_tot = ((Y[ho] - Y[ho].mean(0)) ** 2).sum()
            r2 = (1 - ss_res / ss_tot).item()
            if r2 > best[1]:
                best = (lam, r2)
        lam, r2 = best
        M, b = ridge_fit(X[tr], Y[tr], lam)
        pred = X[ho] @ M + b
        cos_ho = F.cosine_similarity(pred, Y[ho], dim=-1).mean().item()
        maps[S] = (M, b)
        # inject f(h23) at T
        for scale in ["raw", "norm"]:
            nlls = []
            for (c, h, pids, start) in held:
                fz = h[S_HI] @ M + b
                v = _scale_vecs(fz, scale, m[T_INJ], m[S])
                nlls.append(caption_nll(model, tok, pids, c, T=T_INJ, inject=v, start=start))
            out[(S, scale)] = {"norm_score": norm_score(nlls), "lambda": lam,
                               "R2": r2, "cos_ho": cos_ho}
        print(f"{'affine S’=' + str(S):20s} " +
              f"raw {out[(S,'raw')]['norm_score']:6.3f}  norm {out[(S,'norm')]['norm_score']:6.3f}"
              f"   (λ={lam:.0f} R²={r2:.3f} cos={cos_ho:.3f})")
    json.dump({f"{k[0]}_{k[1]}": v for k, v in out.items()}
              | {"direct_lo": direct_lo}, open("scratch_eval/affine_bridge.json", "w"), indent=1)
    print("\nsaved scratch_eval/affine_bridge.json")

    # ---- §14.0 generation metrics (affine, scale=norm) ----
    from src.stage0.prompt_transfer import gen_metrics
    held_g = [(c, pids, start, h[S_HI].shape[0]) for (c, h, pids, start) in held]
    hmap = [h for (c, h, pids, start) in held]
    g2 = torch.Generator().manual_seed(1)
    partner = [(i + 1 + int(torch.randint(len(caps) - 1, (1,), generator=g2))) % len(caps)
               for i in range(len(caps))]
    print("\n=== §14.0 generation metrics (scale=norm) ===")
    print(f"  {'method':18s} {'exact%':>7} {'bleu4':>6} {'noun%':>6} {'first%':>7} {'mm→part%':>9}")

    def mkfn(T, vec):
        def f(i, n_override=None):
            v = vec(i)
            return v[:n_override] if n_override else v
        f.T = T
        return f
    for S in S_LO:
        M, b = maps[S]
        def avec(i, S=S, M=M, b=b):
            return _scale_vecs(hmap[i][S_HI] @ M + b, "norm", m[T_INJ], m[S])
        gm = gen_metrics(model, tok, held_g, mkfn(T_INJ, avec), partner=partner)
        print(f"  affine S'={S:<8d} {gm['exact%']:>7.1f} {gm['bleu4']:>6.3f} "
              f"{gm['noun%']:>6.1f} {gm['first%']:>7.1f} {gm['mm_partner%']:>9.1f}")


if __name__ == "__main__":
    main()
