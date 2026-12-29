"""Stage 0 §5.4-§5.5 — pooled 1-token round-trip (Stage 2 proxy).

Pool the T-token relative coords R to a single r-bar (asp / mean), invert to ONE
vector h-bar, inject it at a single slot position, and ask: does one pooled image
-proxy token still make the caption predictable / recoverable?

Separates pooling loss from inversion loss via baselines (spec §5.4-4):
  (ii)  unconditional   : no injection (lower bound, no image info)
  (iii) pooling-only    : inject mean-pooled REAL H_L (no psi) -> pooling loss only
  psi x pool configs    : inject psi^-1(pool(psi(H)))          -> + inversion loss
Read (spec §5.6): if (iii) already ~= (ii), the bottleneck is 1-token pooling
(-> Stage 2 token count), not inversion.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.rt_pool_eval
"""

from __future__ import annotations

import os

import math
import re

import torch
import torch.nn.functional as F

from src.stage0.anchors import build_anchors, collect_pool_states, fit_stats
from src.stage0.model_io import LayerLInjector, forward_capture, load_qwen_lm
from src.stage0.psi import Psi

L = int(os.environ.get("STAGE0_L", "12"))
N_POOL = 2000
N_EVAL = 30
K = 1792
TAU = 0.05
DEVICE = "cuda"
INSTR = " Describe the image:"
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"

STOP = set(
    "a an the and or of with in on at to for its it is are was were be this that these those by "
    "from as his her their our your my s of over under near next".split()
)


def content_words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2}


def recall(gen_text, cap_text):
    c = content_words(cap_text)
    if not c:
        return float("nan")
    return len(c & content_words(gen_text)) / len(c)


def pool_R(R, method, tau=TAU):
    """R (T, K) over real tokens (pos0 excluded) -> r-bar (K,)."""
    if method == "mean":
        return R.mean(0)
    attn = torch.softmax(R / tau, dim=0)  # asp / CAP: softmax over tokens
    return (attn * R).sum(0)


@torch.no_grad()
def ppl_caption(model, seq, cap_start, L=None, hbar=None):
    """PPL on caption tokens [cap_start:]. hbar (1,1,D) injected at position 1."""
    mask = torch.ones_like(seq)
    if hbar is None:
        logits, _ = forward_capture(model, seq, mask)
    else:
        with LayerLInjector(model, L) as hook:
            hook.set(hbar, start_pos=1, prompt_len=seq.shape[1])
            logits, _ = forward_capture(model, seq, mask)
    lp = F.log_softmax(logits[0, :-1].float(), dim=-1)
    idx = torch.arange(cap_start - 1, seq.shape[1] - 1, device=seq.device)
    return math.exp(-lp[idx, seq[0, idx + 1]].mean().item())


@torch.no_grad()
def generate_from(model, tok, prompt_ids, L=None, hbar=None, max_new=20):
    mask = torch.ones_like(prompt_ids)
    kw = dict(input_ids=prompt_ids, attention_mask=mask, max_new_tokens=max_new,
              do_sample=False, num_beams=1, pad_token_id=tok.eos_token_id)
    if hbar is None:
        out = model.generate(**kw)
    else:
        with LayerLInjector(model, L) as hook:
            hook.set(hbar, start_pos=1, prompt_len=prompt_ids.shape[1])
            out = model.generate(**kw)
    return tok.decode(out[0, prompt_ids.shape[1] :], skip_special_tokens=True)


@torch.no_grad()
def main():
    model, tok = load_qwen_lm(DEVICE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = next(model.parameters()).dtype

    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    pool_caps = df["captions"].tolist()[:N_POOL]
    # eval captions from a disjoint slice
    eval_caps = df["captions"].tolist()[50000 : 50000 + 3 * N_EVAL][: N_EVAL]

    pool = collect_pool_states(model, tok, pool_caps, L)
    mu, W, W_inv = fit_stats(pool)
    A = build_anchors(pool, "random_token", K)
    psis = {"wip": Psi("wip", A, mu, W, W_inv), "w_cos": Psi("w_cos", A, mu, W, W_inv)}
    _, pn = psis["w_cos"].encode(pool)
    wcos_mean_norm = pn.mean()
    print(f"L={L} K={K} pool={tuple(pool.shape)} eval={len(eval_caps)} tau={TAU}")

    nl = tok("\n", return_tensors="pt")["input_ids"][:, :1].to(DEVICE)  # dummy/slot tok
    instr = tok(INSTR, return_tensors="pt")["input_ids"].to(DEVICE)

    # (config name, psi, pooling, norm) ; baselines handled separately
    configs = [
        ("wip/asp", "wip", "asp"), ("wip/mean", "wip", "mean"),
        ("w_cos/asp", "w_cos", "asp"), ("w_cos/mean", "w_cos", "mean"),
    ]
    rows = ["(i) fulltext", "(ii) uncond", "(iii) poolonly"] + [c[0] for c in configs]
    acc = {r: {"ppl": [], "rec": []} for r in rows}
    samples = []

    for ci, cap in enumerate(eval_caps):
        cap_ids = tok(cap, return_tensors="pt").to(DEVICE)["input_ids"]
        if cap_ids.shape[1] < 3:
            continue
        _, hs = forward_capture(model, cap_ids, torch.ones_like(cap_ids))
        H = hs[L][0].float()  # (T, D)
        ppl_seq = torch.cat([nl, nl, cap_ids], dim=1)  # [dummy][slot][caption]
        gen_prompt = torch.cat([nl, nl, instr], dim=1)  # [dummy][slot][instr]

        # baseline (i) full-text: real caption tokens in the slot region (upper bound)
        ft_prompt = torch.cat([nl, cap_ids, instr], dim=1)
        ft_gen = generate_from(model, tok, ft_prompt)
        acc["(i) fulltext"]["rec"].append(recall(ft_gen, cap))
        acc["(i) fulltext"]["ppl"].append(float("nan"))
        # baseline (ii) unconditional
        acc["(ii) uncond"]["ppl"].append(ppl_caption(model, ppl_seq, 2))
        acc["(ii) uncond"]["rec"].append(recall(generate_from(model, tok, gen_prompt), cap))
        # baseline (iii) pooling-only: mean of REAL states, no psi
        hbar3 = H[1:].mean(0).view(1, 1, -1).to(dt)
        acc["(iii) poolonly"]["ppl"].append(ppl_caption(model, ppl_seq, 2, L=L, hbar=hbar3))
        acc["(iii) poolonly"]["rec"].append(
            recall(generate_from(model, tok, gen_prompt, L=L, hbar=hbar3), cap)
        )
        # psi x pool
        for name, pkey, pool_m in configs:
            psi = psis[pkey]
            R, _ = psi.encode(H)
            rbar = pool_R(R[1:], pool_m)
            norm = "none" if pkey == "wip" else "mean"
            hbar = psi.decode(rbar.unsqueeze(0), norm=norm, mean_norm=wcos_mean_norm).view(1, 1, -1).to(dt)
            gen = generate_from(model, tok, gen_prompt, L=L, hbar=hbar)
            acc[name]["ppl"].append(ppl_caption(model, ppl_seq, 2, L=L, hbar=hbar))
            acc[name]["rec"].append(recall(gen, cap))
            if ci < 3 and name == "wip/asp":
                samples.append((cap, ft_gen, gen))

    def m(x):
        x = [v for v in x if v == v]
        return sum(x) / len(x) if x else float("nan")

    print(f"\n{'row':16s} caption-PPL  content-recall%   (lower PPL / higher recall better)")
    for r in rows:
        print(f"{r:16s} {m(acc[r]['ppl']):8.2f}     {100*m(acc[r]['rec']):5.1f}")
    print("\nread: (iii)≈(ii) -> bottleneck is pooling not inversion; psi≈(iii) -> inversion clean.")
    print("\n--- qualitative (caption | fulltext-gen | wip/asp-gen) ---")
    for cap, ft, g in samples:
        print(f"  CAP : {cap}")
        print(f"  FULL: {ft[:80]!r}")
        print(f"  WIP : {g[:80]!r}")


if __name__ == "__main__":
    main()
