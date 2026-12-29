"""Stage 0 §5.2-§5.3 — generation round-trip harness (ref vs rt).

For held-out captions: round-trip the caption's layer-L states through psi/pinv,
re-inject at layers[L], and measure whether the LLM (a) continues the same text
and (b) predicts a held-out paraphrase as well as from the real states.

Metrics: cos(Hhat_L, H_L), cos(Hhat_last, H_last), continuation exact-match +
BLEU-4 vs ref, and ΔPPL = PPL_rt - PPL_ref on the paraphrase suffix.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.generate_eval
"""

from __future__ import annotations

import os

import math
from collections import Counter

import torch
import torch.nn.functional as F

from src.stage0.anchors import build_anchors, collect_pool_states, fit_stats
from src.stage0.model_io import LayerLInjector, forward_capture, load_qwen_lm
from src.stage0.psi import MODES, Psi

L = int(os.environ.get("STAGE0_L", "12"))
N_POOL = 2000
N_EVAL = 30
K = 1792
DEVICE = "cuda"
CONNECTIVE = " In other words,"
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"

# (name, mode, cos-norm) — wip ignores norm
CONFIGS = [
    ("wip", "wip", "none"),
    ("w_cos/oracle", "w_cos", "oracle"),
    ("w_cos/mean", "w_cos", "mean"),
    ("raw_cos/oracle", "raw_cos", "oracle"),
]


def bleu4(ref, hyp):
    if not hyp:
        return 0.0
    logp = 0.0
    for n in range(1, 5):
        rc = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
        hc = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
        overlap = sum((hc & rc).values())
        total = max(sum(hc.values()), 1)
        p = overlap / total if overlap > 0 else 1e-9
        logp += 0.25 * math.log(p)
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / max(len(hyp), 1))
    return bp * math.exp(logp)


def build_eval_pairs(df, n, start_row):
    """Pick n images (rows >= start_row) with >=2 captions: (eval, paraphrase)."""
    seen, pairs = set(), []
    sub = df.iloc[start_row:]
    for ip, grp in sub.groupby("image_path"):
        caps = grp["captions"].tolist()
        if len(caps) >= 2 and ip not in seen:
            seen.add(ip)
            pairs.append((caps[0], caps[1]))
        if len(pairs) >= n:
            break
    return pairs


def roundtrip_H(psi, H, norm, mean_norm):
    """H (T, D) -> Hhat (T, D); position 0 preserved."""
    r, pn = psi.encode(H)
    Hhat = psi.decode(r, norm=norm, pre_norm=pn, mean_norm=mean_norm)
    out = H.clone()
    out[1:] = Hhat[1:].float()
    return out


@torch.no_grad()
def ppl_suffix(model, full_ids, suffix_start, L=None, inject_h=None):
    mask = torch.ones_like(full_ids)
    if inject_h is None:
        logits, _ = forward_capture(model, full_ids, mask)
    else:
        with LayerLInjector(model, L) as hook:
            hook.set(inject_h[:, 1:, :], start_pos=1, prompt_len=full_ids.shape[1])
            logits, _ = forward_capture(model, full_ids, mask)
    logits = logits[0].float()
    tgt = full_ids[0]
    # predict token t from position t-1
    lp = F.log_softmax(logits[:-1], dim=-1)
    idx = torch.arange(suffix_start - 1, full_ids.shape[1] - 1, device=full_ids.device)
    tok_lp = lp[idx, tgt[idx + 1]]
    return math.exp(-tok_lp.mean().item())


@torch.no_grad()
def greedy_continue(model, tok, ids, max_new=20, L=None, inject_h=None):
    mask = torch.ones_like(ids)
    kw = dict(
        input_ids=ids, attention_mask=mask, max_new_tokens=max_new,
        do_sample=False, num_beams=1, pad_token_id=tok.eos_token_id,
    )
    if inject_h is None:
        out = model.generate(**kw)
    else:
        with LayerLInjector(model, L) as hook:
            hook.set(inject_h[:, 1:, :], start_pos=1, prompt_len=ids.shape[1])
            out = model.generate(**kw)
    return out[0, ids.shape[1] :].tolist()


@torch.no_grad()
def main():
    model, tok = load_qwen_lm(DEVICE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = next(model.parameters()).dtype

    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    pool_caps = df["captions"].tolist()[:N_POOL]
    pairs = build_eval_pairs(df, N_EVAL, start_row=50000)

    pool = collect_pool_states(model, tok, pool_caps, L)
    mu, W, W_inv = fit_stats(pool)
    A = build_anchors(pool, "random_token", K)
    psis = {name: Psi(mode, A, mu, W, W_inv) for name, mode, _ in CONFIGS}
    mean_norm = {}
    for name, mode, _ in CONFIGS:
        if mode == "wip":
            mean_norm[name] = None
        else:
            _, pn = psis[name].encode(pool)
            mean_norm[name] = pn.mean()
    print(f"L={L} K={K} pool={tuple(pool.shape)} eval_pairs={len(pairs)}")

    acc = {name: {"cosL": [], "cosLast": [], "em": [], "bleu": [], "dppl": []}
           for name, _, _ in CONFIGS}

    for cap, para in pairs:
        cap_ids = tok(cap, return_tensors="pt").to(DEVICE)["input_ids"]
        T = cap_ids.shape[1]
        if T < 3:
            continue
        _, hs = forward_capture(model, cap_ids, torch.ones_like(cap_ids))
        H_L, H_last = hs[L][0].float(), hs[23][0].float()
        ref_cont = greedy_continue(model, tok, cap_ids)

        # PPL sequence
        pre_ids = tok(cap + CONNECTIVE, return_tensors="pt")["input_ids"][0]
        full_ids = tok(cap + CONNECTIVE + " " + para, return_tensors="pt").to(DEVICE)["input_ids"]
        if not torch.equal(full_ids[0, : T], cap_ids[0]):
            continue  # BPE boundary shifted the caption span; skip (rare)
        sfx = len(pre_ids)
        ppl_ref = ppl_suffix(model, full_ids, sfx)
        H_L_full = forward_capture(model, full_ids, torch.ones_like(full_ids))[1][L][0].float()

        for name, mode, cnorm in CONFIGS:
            psi = psis[name]
            norm = "none" if mode == "wip" else cnorm
            Hhat = roundtrip_H(psi, H_L, norm, mean_norm[name])
            acc[name]["cosL"].append(
                F.cosine_similarity(Hhat[1:], H_L[1:], dim=-1).mean().item()
            )
            # cos_last via hooked forward
            with LayerLInjector(model, L) as hook:
                hook.set(Hhat.unsqueeze(0)[:, 1:, :].to(dt), start_pos=1, prompt_len=T)
                _, hs2 = forward_capture(model, cap_ids, torch.ones_like(cap_ids))
            acc[name]["cosLast"].append(
                F.cosine_similarity(hs2[23][0].float()[1:], H_last[1:], dim=-1).mean().item()
            )
            # continuation
            rt_cont = greedy_continue(model, tok, cap_ids, L=L, inject_h=Hhat.unsqueeze(0).to(dt))
            n = min(len(ref_cont), len(rt_cont))
            acc[name]["em"].append(
                sum(a == b for a, b in zip(ref_cont[:n], rt_cont[:n])) / max(n, 1)
            )
            acc[name]["bleu"].append(bleu4(ref_cont, rt_cont))
            # ΔPPL: round-trip only caption positions in the full sequence
            Hfull = H_L_full.clone()
            Hfull[1:T] = roundtrip_H(psi, H_L_full[:T], norm, mean_norm[name])[1:T]
            ppl_rt = ppl_suffix(model, full_ids, sfx, L=L, inject_h=Hfull.unsqueeze(0).to(dt))
            acc[name]["dppl"].append(ppl_rt - ppl_ref)

    def mean(x):
        return sum(x) / len(x) if x else float("nan")

    print(f"\n{'config':16s} cos_L   cos_last  exact%  BLEU-4  ΔPPL")
    for name, _, _ in CONFIGS:
        a = acc[name]
        print(f"{name:16s} {mean(a['cosL']):.4f}  {mean(a['cosLast']):.4f}   "
              f"{100*mean(a['em']):5.1f}  {mean(a['bleu']):.4f}  {mean(a['dppl']):+.3f}")
    print(f"\n(ref PPL avg over pairs; ΔPPL≈0 + high BLEU/exact = round-trip preserves caption)")


if __name__ == "__main__":
    main()
