"""Stage 0 — N-token prefix sweep (E16): how many injected tokens recover the caption?

Interpolates between rt-pool (N=1, fails) and full-token rt (N=T, works). The T
real token relative-coords are split into N contiguous chunks, each pooled
(asp/mean) and inverted to one state, and the N states are injected into N slots:
    [dummy][slot_1..slot_N][caption]   (PPL on caption)
    [dummy][slot_1..slot_N] Describe the image:   (greedy -> content recall)

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.rt_ntoken_eval
"""

from __future__ import annotations

import os

import torch

from src.stage0.anchors import build_anchors, collect_pool_states, fit_stats
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.psi import Psi
from src.stage0.rt_pool_eval import INSTR, generate_from, ppl_caption, recall

L = int(os.environ.get("STAGE0_L", "12"))
N_POOL = 2000
N_EVAL = 25
K = 1792
TAU = 0.05
NS = [1, 2, 4, 8, 16, 32]
DEVICE = "cuda"
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"


def chunk_pool(R_real, N, method, tau=TAU):
    """R_real (T', K) -> (min(N,T'), K): N contiguous chunks, each asp/mean pooled."""
    T = R_real.shape[0]
    N = min(N, T)
    b = torch.linspace(0, T, N + 1).round().long()
    out = []
    for i in range(N):
        seg = R_real[b[i] : max(b[i + 1], b[i] + 1)]
        if method == "mean":
            out.append(seg.mean(0))
        else:
            attn = torch.softmax(seg / tau, dim=0)
            out.append((attn * seg).sum(0))
    return torch.stack(out)  # (N, K)


@torch.no_grad()
def main():
    model, tok = load_qwen_lm(DEVICE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = next(model.parameters()).dtype

    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    pool_caps = df["captions"].tolist()[:N_POOL]
    eval_caps = df["captions"].tolist()[50000 : 50000 + 3 * N_EVAL][:N_EVAL]

    pool = collect_pool_states(model, tok, pool_caps, L)
    mu, W, W_inv = fit_stats(pool)
    A = build_anchors(pool, "random_token", K)
    psi = Psi("wip", A, mu, W, W_inv)
    print(f"L={L} K={K} pool={tuple(pool.shape)} eval={len(eval_caps)} psi=wip tau={TAU}")

    nl = tok("\n", return_tensors="pt")["input_ids"][:, :1].to(DEVICE)
    instr = tok(INSTR, return_tensors="pt")["input_ids"].to(DEVICE)

    # references
    ref = {"uncond_ppl": [], "uncond_rec": [], "full_rec": []}
    rows = {(pm, n): {"ppl": [], "rec": []} for pm in ("asp", "mean") for n in NS}

    for cap in eval_caps:
        cap_ids = tok(cap, return_tensors="pt").to(DEVICE)["input_ids"]
        if cap_ids.shape[1] < 4:
            continue
        _, hs = forward_capture(model, cap_ids, torch.ones_like(cap_ids))
        H = hs[L][0].float()
        R, _ = psi.encode(H)
        R_real = R[1:]  # drop pos0

        # references (N=0 uncond ; full-text upper bound)
        base_seq = torch.cat([nl, nl, cap_ids], dim=1)
        ref["uncond_ppl"].append(ppl_caption(model, base_seq, 2))
        ref["uncond_rec"].append(recall(generate_from(model, tok, torch.cat([nl, nl, instr], 1)), cap))
        ref["full_rec"].append(recall(generate_from(model, tok, torch.cat([nl, cap_ids, instr], 1)), cap))

        for pm in ("asp", "mean"):
            for n in NS:
                rbars = chunk_pool(R_real, n, pm)          # (n', K)
                hb = psi.decode(rbars, norm="none").view(1, -1, psi.A.shape[1]).to(dt)
                nn = hb.shape[1]
                slots = nl.repeat(1, nn)
                ppl_seq = torch.cat([nl, slots, cap_ids], dim=1)
                gen_prompt = torch.cat([nl, slots, instr], dim=1)
                rows[(pm, n)]["ppl"].append(
                    ppl_caption(model, ppl_seq, 1 + nn, L=L, hbar=hb)
                )
                rows[(pm, n)]["rec"].append(
                    recall(generate_from(model, tok, gen_prompt, L=L, hbar=hb), cap)
                )

    def m(x):
        x = [v for v in x if v == v]
        return sum(x) / len(x) if x else float("nan")

    print(f"\nreferences: uncond(N=0) PPL={m(ref['uncond_ppl']):.1f} rec={100*m(ref['uncond_rec']):.1f}%"
          f" | full-text rec={100*m(ref['full_rec']):.1f}%")
    print(f"\nwip N-token sweep (caption-PPL / content-recall%):")
    print(f"  {'N':>4}   {'asp':>16}   {'mean':>16}")
    for n in NS:
        a, me = rows[("asp", n)], rows[("mean", n)]
        print(f"  {n:>4}   {m(a['ppl']):7.1f} / {100*m(a['rec']):4.1f}   "
              f"{m(me['ppl']):7.1f} / {100*m(me['rec']):4.1f}")
    print("\nread: PPL should fall toward full-text and recall rise as N grows.")


if __name__ == "__main__":
    main()
