"""Stage 0 — injection-LAYER sweep: where should a few-token pooled prefix go?

Finding ③ showed pooled injection propagates at a middle layer (L=12) but fails
at the alignment layer (L=23, no layers left to integrate). This sweeps L to find
the sweet spot, and puts it next to each layer's mutual-kNN alignment score
(alignment peaks late, propagation needs middle -> a tradeoff curve).

Fixed: N=8 chunks, asp pooling, wip, K=1792. Metric: caption-PPL (lower=better).

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.rt_lsweep
"""

from __future__ import annotations

import ast

import pandas as pd
import torch

from src.stage0.anchors import build_anchors, fit_stats
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.psi import Psi
from src.stage0.rt_ntoken_eval import chunk_pool
from src.stage0.rt_pool_eval import ppl_caption

LAYERS = [6, 9, 12, 15, 18, 21, 23]
N_POOL = 2000
N_EVAL = 25
K = 1792
N_TOK = 8
DEVICE = "cuda"
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
ALIGN_CSV = ("results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m/"
             "df_alignment_5000_mutual_knnrice_True.csv")


@torch.no_grad()
def collect_multi(model, tok, caps, layers, bs=64):
    """One forward pass -> dict L -> (N,D) pool states (pos0 + pad excluded)."""
    out = {L: [] for L in layers}
    for i in range(0, len(caps), bs):
        enc = tok(caps[i : i + bs], return_tensors="pt", padding=True).to(DEVICE)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        m = enc["attention_mask"].bool().clone()
        m[:, 0] = False
        for L in layers:
            out[L].append(hs[L].float()[m])
    return {L: torch.cat(v, 0) for L, v in out.items()}


def align_by_txt_layer():
    df = pd.read_csv(ALIGN_CSV)
    df["ty"] = df["indices"].apply(lambda s: ast.literal_eval(s)[1])
    return df.groupby("ty")["alignment_score"].max().to_dict()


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
    align = align_by_txt_layer()

    pools = collect_multi(model, tok, pool_caps, LAYERS)
    psis = {}
    for L in LAYERS:
        mu, W, W_inv = fit_stats(pools[L])
        A = build_anchors(pools[L], "random_token", K)
        psis[L] = Psi("wip", A, mu, W, W_inv)
    print(f"K={K} N={N_TOK} asp wip | pool_tok={pools[LAYERS[0]].shape[0]} eval={len(eval_caps)}")

    nl = tok("\n", return_tensors="pt")["input_ids"][:, :1].to(DEVICE)
    acc = {L: [] for L in LAYERS}
    uncond = []
    for cap in eval_caps:
        cap_ids = tok(cap, return_tensors="pt").to(DEVICE)["input_ids"]
        if cap_ids.shape[1] < 4:
            continue
        _, hs = forward_capture(model, cap_ids, torch.ones_like(cap_ids))
        slots = nl.repeat(1, N_TOK)
        ppl_seq = torch.cat([nl, slots, cap_ids], dim=1)
        uncond.append(ppl_caption(model, ppl_seq, 1 + N_TOK))  # no injection
        for L in LAYERS:
            H = hs[L][0].float()
            R, _ = psis[L].encode(H)
            rbars = chunk_pool(R[1:], N_TOK, "asp")
            hb = psis[L].decode(rbars, norm="none").view(1, -1, psis[L].A.shape[1]).to(dt)
            nn = hb.shape[1]
            seq = torch.cat([nl, nl.repeat(1, nn), cap_ids], dim=1)
            acc[L].append(ppl_caption(model, seq, 1 + nn, L=L, hbar=hb))

    def m(x):
        return sum(x) / len(x) if x else float("nan")

    u = m(uncond)
    print(f"\nuncond (N=0) caption-PPL = {u:.1f}\n")
    print(f"  {'L':>3}  {'N8-PPL':>7}  {'Δvs uncond':>10}  {'mutual-kNN':>10}")
    for L in LAYERS:
        p = m(acc[L])
        print(f"  {L:>3}  {p:7.1f}  {u - p:+10.1f}  {align.get(L, float('nan')):10.4f}")
    print("\nlower PPL / more negative Δ = better injection layer; mutual-kNN = alignment quality.")


if __name__ == "__main__":
    main()
