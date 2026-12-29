"""Stage 0b — prompt-transfer PoC (Patchscopes/SelfIE style). GATES first.

Spec: Stage0b_spec.md. A caption is forwarded alone (run A) to get layer-S hidden
states; those are injected into the empty slots of a SEPARATE "repeat" prompt at
layer T (run B), testing whether the frozen base LLM reads the caption out.

This file (so far) implements the three §8 gates before any sweep:
  (a) prompt quality : `text` condition exact-match on dev (>= 0.8 to pass)
  (b) hook identity  : index-mode re-inject of the prompt's own hidden_states[T]
                       at the slot must reproduce logits (bit-exact)
  (c) placeholder 1-token check + per-layer norm table (§4.3)

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.prompt_transfer --gates
"""

from __future__ import annotations

import argparse
import json
import re

import torch
import torch.nn.functional as F

from src.stage0.model_io import LayerLInjector, forward_capture, load_qwen_lm

DEVICE = "cuda"
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
PLACEHOLDER = " ?"
DEMO1 = "A cat sleeps on a sofa."
DEMO2 = "Two men are playing tennis on a court."
N_DEV = 50


def build_prompt(tok, slots_text, caption_in_slot=False, caption=None):
    """Few-shot repeat prompt STRING. Used for the `text`/`none`-string paths and
    for generation. For slot injection use build_prompt_ids (token-exact)."""
    body = (
        f"Sentence: {DEMO1}\nRepeat: {DEMO1}\n\n"
        f"Sentence: {DEMO2}\nRepeat: {DEMO2}\n\n"
    )
    mid = f" {caption}" if caption_in_slot else (slots_text or "")
    return body + f"Sentence:{mid}\nRepeat:"


def build_prompt_ids(tok, n):
    """Token-exact prompt: [..'Sentence:'][ ph * n]['\\nRepeat:'] so the n slot
    tokens are EXACTLY ph_id (string concat merges ' ?'+'\\n' otherwise). Returns
    (ids 1D, slot_start). Caption tokens get appended by caption_nll."""
    ph = tok(PLACEHOLDER, add_special_tokens=False)["input_ids"][0]
    pre = (f"Sentence: {DEMO1}\nRepeat: {DEMO1}\n\n"
           f"Sentence: {DEMO2}\nRepeat: {DEMO2}\n\nSentence:")
    pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
    suf_ids = tok("\nRepeat:", add_special_tokens=False)["input_ids"]
    ids = pre_ids + [ph] * n + suf_ids
    return torch.tensor(ids), len(pre_ids)


def dev_captions(tok, n, lo=6, hi=20, seed=0):
    import torch as T
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    # one caption per image, token count in [lo,hi]
    caps = df.groupby("image_path")["captions"].first().tolist()
    g = T.Generator().manual_seed(seed)
    order = T.randperm(len(caps), generator=g).tolist()
    out = []
    for i in order:
        c = caps[i]
        ntok = len(tok(c, add_special_tokens=False)["input_ids"])
        if lo <= ntok <= hi:
            out.append(c)
        if len(out) >= n:
            break
    return out


@torch.no_grad()
def greedy(model, tok, prompt, max_new=28):
    ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                         max_new_tokens=max_new, do_sample=False, num_beams=1,
                         pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text.split("\n")[0].strip()  # stop at newline


def _norm_caption(s):
    return re.sub(r"\s+", " ", s.strip().rstrip(".").lower())


@torch.no_grad()
def gate_a_prompt(model, tok, caps):
    """`text` condition: caption placed as text in the slot, generate, exact-match."""
    hits = 0
    for c in caps:
        gen = greedy(model, tok, build_prompt(tok, None, caption_in_slot=True, caption=c))
        if _norm_caption(gen) == _norm_caption(c):
            hits += 1
    return hits / len(caps)


@torch.no_grad()
def gate_b_hook(model, tok, caps):
    """Index-mode identity: take the prompt's own hidden_states[T] at the slot
    positions and re-inject them -> logits must match the clean run."""
    worst_cos, worst_maxd = 1.0, 0.0
    for L in (6, 12):
        for c in caps[:5]:
            prompt = build_prompt(tok, None, caption_in_slot=True, caption=c)
            ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
            T_ = ids.shape[1]
            ref, hs = forward_capture(model, ids, torch.ones_like(ids))
            # re-inject hidden_states[L] at positions [1:T_] in index mode
            with LayerLInjector(model, L) as inj:
                inj.set(hs[L][:, 1:, :], start_pos=1, fire="index")
                lg, _ = forward_capture(model, ids, torch.ones_like(ids))
            cos = F.cosine_similarity(ref.float().flatten(), lg.float().flatten(), dim=0).item()
            maxd = (ref.float() - lg.float()).abs().max().item()
            worst_cos = min(worst_cos, cos)
            worst_maxd = max(worst_maxd, maxd)
    return worst_cos, worst_maxd


@torch.no_grad()
def gate_c_norms(model, tok, caps):
    """Placeholder 1-token check + per-layer norm table (pos0 vs pos>=1)."""
    ph_ids = tok(PLACEHOLDER, add_special_tokens=False)["input_ids"]
    ph_ok = len(ph_ids) == 1
    # per-layer norm from a handful of plain captions
    sums = {}  # L -> (count, sum_norm, sumsq) for pos>=1 ; and pos0 separately
    import collections
    acc = collections.defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0])  # cnt,sum,sumsq,cnt0,sum0
    for c in caps[:30]:
        ids = tok(c, return_tensors="pt").to(DEVICE)["input_ids"]
        _, hs = forward_capture(model, ids, torch.ones_like(ids))
        for L in range(24):
            h = hs[L][0].float()
            n = h.norm(dim=-1)
            a = acc[L]
            a[3] += 1; a[4] += n[0].item()                 # pos0
            rest = n[1:]
            a[0] += rest.numel(); a[1] += rest.sum().item(); a[2] += (rest**2).sum().item()
    table = {}
    for L, (cnt, s, sq, c0, s0) in acc.items():
        mean = s / cnt
        std = (sq / cnt - mean**2) ** 0.5
        table[L] = {"mean_pos>=1": round(mean, 2), "std_pos>=1": round(std, 2),
                    "mean_pos0": round(s0 / c0, 2)}
    return ph_ok, ph_ids, table


ST_PAIRS = {6: [0, 1, 3, 6], 12: [0, 1, 3, 6, 9, 12],
            18: [0, 1, 3, 6, 9, 18], 23: [0, 1, 3, 6, 9, 23]}
# §13.1 "where does it break": fill the 18->23 gap. T in {1,3,6}, all scales.
ST_PAIRS_EXT = {19: [1, 3, 6], 20: [1, 3, 6], 21: [1, 3, 6], 22: [1, 3, 6]}


@torch.no_grad()
def run_A(model, tok, caption, S_layers):
    """Forward caption alone -> {S: (n, D) states at pos>=1}. n = T_cap - 1."""
    ids = tok(caption, return_tensors="pt").to(DEVICE)["input_ids"]
    _, hs = forward_capture(model, ids, torch.ones_like(ids))
    return {S: hs[S][0, 1:, :].float() for S in S_layers}, ids.shape[1] - 1


def _scale_vecs(v, scale, m_T, m_S):
    """v (n, D) -> scaled. raw / norm (per-vec to m_T) / ratio (uniform m_T/m_S)."""
    if scale == "raw":
        return v
    if scale == "norm":
        return v * (m_T / v.norm(dim=-1, keepdim=True).clamp(min=1e-8))
    if scale == "ratio":
        return v * (m_T / m_S)
    raise ValueError(scale)


@torch.no_grad()
def caption_nll(model, tok, prompt_ids, caption, T=None, inject=None, start=1):
    """Teacher-forcing mean NLL of `" {caption}"` tokens after prompt_ids (1D tensor
    or a prompt string). inject: (n,D) slot states for layers[T] (index-mode) or None."""
    if isinstance(prompt_ids, str):
        pre_ids = tok(prompt_ids, return_tensors="pt")["input_ids"][0]
    else:
        pre_ids = prompt_ids
    cap_ids = tok(" " + caption, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    full = torch.cat([pre_ids, cap_ids]).unsqueeze(0).to(DEVICE)
    sfx = len(pre_ids)
    if inject is None:
        logits, _ = forward_capture(model, full, torch.ones_like(full))
    else:
        with LayerLInjector(model, T) as hook:
            hook.set(inject.unsqueeze(0), start_pos=start, fire="index")
            logits, _ = forward_capture(model, full, torch.ones_like(full))
    lp = F.log_softmax(logits[0, :-1].float(), dim=-1)
    idx = torch.arange(sfx - 1, full.shape[1] - 1, device=full.device)
    return (-lp[idx, full[0, idx + 1]]).mean().item()


@torch.no_grad()
def greedy_inject(model, tok, prompt_ids, start, T=None, inject=None, max_new=28):
    """Greedy gen from prompt_ids (1D). inject (n,D) at layers[T] slot (index mode)."""
    ids = prompt_ids.unsqueeze(0).to(DEVICE)
    kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
              do_sample=False, num_beams=1, pad_token_id=tok.eos_token_id)
    if inject is None:
        out = model.generate(**kw)
    else:
        with LayerLInjector(model, T) as hook:
            hook.set(inject.unsqueeze(0), start_pos=start, fire="index")
            out = model.generate(**kw)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()


@torch.no_grad()
def gen_metrics(model, tok, held, inject_fn, partner=None, max_extra=8):
    """§14.0 generation metrics for a bridge/affine method. ``held`` = list of
    (caption, prompt_ids, start, n). ``inject_fn(i)`` returns the (n,D) vectors to
    inject for caption i (already scaled). ``partner[i]`` (opt) = partner index for
    mm→partner. Returns dict of exact%/BLEU4/noun%/first%/mm_partner%."""
    from src.stage0.rt_pool_eval import recall
    from src.stage0.generate_eval import bleu4
    em = bl = nr = ft = mm = 0.0
    for i, (c, pids, start, n) in enumerate(held):
        vi = inject_fn(i)
        gen = greedy_inject(model, tok, pids, start, T=inject_fn.T, inject=vi, max_new=n + max_extra)
        rt = tok(" " + c, add_special_tokens=False)["input_ids"]
        gt = tok(" " + gen, add_special_tokens=False)["input_ids"]
        em += 1.0 if _norm_caption(gen) == _norm_caption(c) else 0.0
        bl += bleu4(rt, gt); nr += recall(gen, c)
        ft += 1.0 if (gt and rt and gt[0] == rt[0]) else 0.0
        if partner is not None:
            vmm = inject_fn(partner[i], n_override=n)
            gmm = greedy_inject(model, tok, pids, start, T=inject_fn.T, inject=vmm, max_new=n + max_extra)
            mm += recall(gmm, held[partner[i]][0])
    N = len(held)
    out = {"exact%": 100 * em / N, "bleu4": bl / N, "noun%": 100 * nr / N, "first%": 100 * ft / N}
    if partner is not None:
        out["mm_partner%"] = 100 * mm / N
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gates", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--gen", action="store_true", help="generation metrics on top settings")
    p.add_argument("--ext", action="store_true", help="§13.1: add S in 19-22 (break-point)")
    p.add_argument("--scales", default="raw,norm,ratio")
    args = p.parse_args()

    model, tok = load_qwen_lm(DEVICE)
    caps = dev_captions(tok, N_DEV)
    print(f"dev captions: {len(caps)} (token 6-20)")

    print("\n=== gate (c): placeholder + per-layer norm table ===")
    ph_ok, ph_ids, table = gate_c_norms(model, tok, caps)
    print(f"  placeholder {PLACEHOLDER!r}: 1-token={ph_ok} ids={ph_ids}")
    print(f"  {'L':>3} {'mean_pos>=1':>12} {'std':>7} {'mean_pos0':>10}")
    for L in sorted(table):
        t = table[L]
        print(f"  {L:>3} {t['mean_pos>=1']:>12} {t['std_pos>=1']:>7} {t['mean_pos0']:>10}")

    print("\n=== gate (b): hook identity (index mode) ===")
    cos, maxd = gate_b_hook(model, tok, caps)
    print(f"  worst identity logit cos={cos:.6f} maxΔ={maxd:.4f}  "
          f"{'PASS' if cos > 0.9999 else 'FAIL'}")

    print("\n=== gate (a): prompt quality (`text` exact-match) ===")
    em = gate_a_prompt(model, tok, caps)
    print(f"  text exact-match = {em:.3f} ({int(em*len(caps))}/{len(caps)})  "
          f"{'PASS' if em >= 0.8 else 'FAIL -> enrich prompt (3 demos / reword)'}")
    if not args.sweep:
        return

    # ---- §8-4 dev sweep ----
    scales = args.scales.split(",")
    _, _, table = gate_c_norms(model, tok, caps)
    m = {L: table[L]["mean_pos>=1"] for L in table}
    st_pairs = dict(ST_PAIRS)
    if args.ext:
        st_pairs.update(ST_PAIRS_EXT)  # §13.1 S=19..22
    S_layers = sorted(st_pairs)
    print(f"\n=== dev sweep: {len(caps)} caps, scales={scales}, S={S_layers} ===")

    # precompute run-A states + mismatch partners (same n)
    g = torch.Generator().manual_seed(0)
    A, ns = [], []
    for c in caps:
        st, n = run_A(model, tok, c, S_layers)
        A.append(st); ns.append(n)
    # mismatch partner: another caption with same n (else first with n'>=n)
    partner = []
    for i, n in enumerate(ns):
        cand = [j for j in range(len(caps)) if j != i and ns[j] == n]
        if not cand:
            cand = [j for j in range(len(caps)) if j != i and ns[j] > n]
        if not cand:  # n is the max -> fall back to any other caption (truncate later)
            cand = [j for j in range(len(caps)) if j != i]
        j = cand[torch.randint(len(cand), (1,), generator=g).item()]
        partner.append(j)

    # none / text baselines (S,T,scale-independent), per-caption with real slot width
    results = {}  # (S,T,scale) -> dict
    base_none, base_text, prompt_ids, starts = [], [], [], []
    for i, c in enumerate(caps):
        pids, start = build_prompt_ids(tok, ns[i])
        prompt_ids.append(pids); starts.append(start)
        base_none.append(caption_nll(model, tok, pids, c))
        pre_text = build_prompt(tok, None, caption_in_slot=True, caption=c)
        base_text.append(caption_nll(model, tok, pre_text, c))

    import math
    for S in S_layers:
        for T in st_pairs[S]:
            for scale in scales:
                if scale == "ratio" and T == S:
                    continue  # identical to raw when T==S
                norm_s, wins = [], []
                for i, c in enumerate(caps):
                    n = ns[i]; start = starts[i]; pre = prompt_ids[i]
                    vi = _scale_vecs(A[i][S], scale, m[T], m[S])
                    pm = A[partner[i]][S]
                    if pm.shape[0] < n:  # max-n fallback: tile to fill n slots
                        pm = pm.repeat((n // pm.shape[0]) + 1, 1)
                    vm = _scale_vecs(pm[:n], scale, m[T], m[S])
                    nll_i = caption_nll(model, tok, pre, c, T=T, inject=vi, start=start)
                    nll_m = caption_nll(model, tok, pre, c, T=T, inject=vm, start=start)
                    lp_none, lp_text = base_none[i], base_text[i]
                    sc = (lp_none - nll_i) / (lp_none - lp_text + 1e-6)
                    norm_s.append(sc); wins.append(1.0 if nll_i < nll_m else 0.0)
                results[(S, T, scale)] = {
                    "norm_score_mean": sum(norm_s) / len(norm_s),
                    "win_rate": sum(wins) / len(wins),
                }
    # report: best settings
    print(f"\n{'S':>3} {'T':>3} {'scale':>6} {'norm_score':>11} {'win_rate':>9}")
    for k in sorted(results, key=lambda x: -results[x]["norm_score_mean"]):
        r = results[k]
        print(f"  {k[0]:>3} {k[1]:>3} {k[2]:>6} {r['norm_score_mean']:>11.3f} {r['win_rate']:>9.3f}")
    json.dump({f"{k[0]}_{k[1]}_{k[2]}": v for k, v in results.items()},
              open("scratch_eval/prompt_transfer_dev.json", "w"), indent=1)
    print("\nsaved scratch_eval/prompt_transfer_dev.json")

    if not args.gen:
        return
    # ---- §6 generation metrics on top settings (dev) ----
    from src.stage0.rt_pool_eval import recall
    from src.stage0.generate_eval import bleu4
    GEN_SETTINGS = [(6, 3, "ratio"), (12, 3, "ratio"), (18, 3, "norm"),
                    (23, 1, "raw"), (23, 23, "raw")]
    # none/text generation (S,T,scale-independent) + partner (mismatch) refs
    none_gen = [greedy_inject(model, tok, prompt_ids[i], starts[i], max_new=ns[i] + 8)
                for i in range(len(caps))]
    text_gen = [greedy(model, tok, build_prompt(tok, None, caption_in_slot=True, caption=c))
                for c in caps]
    print("\n=== generation metrics (dev, top settings) ===")
    print(f"  {'S':>3} {'T':>3} {'scale':>6} {'exact%':>7} {'BLEU4':>6} {'noun%':>6} "
          f"{'first%':>7} {'mm→partner%':>11}")
    samples = []
    for (S, T, scale) in GEN_SETTINGS:
        em = bl = nr = ft = mm_part = 0.0
        for i, c in enumerate(caps):
            n = ns[i]; pre = prompt_ids[i]; start = starts[i]
            vi = _scale_vecs(A[i][S], scale, m[T], m[S])
            gen = greedy_inject(model, tok, pre, start, T=T, inject=vi, max_new=n + 8)
            # mismatch: inject partner's states, does gen match the PARTNER caption?
            pm = A[partner[i]][S]
            if pm.shape[0] < n:
                pm = pm.repeat((n // pm.shape[0]) + 1, 1)
            vm = _scale_vecs(pm[:n], scale, m[T], m[S])
            gen_mm = greedy_inject(model, tok, pre, start, T=T, inject=vm, max_new=n + 8)
            ref_toks = tok(" " + c, add_special_tokens=False)["input_ids"]
            gen_toks = tok(" " + gen, add_special_tokens=False)["input_ids"]
            em += 1.0 if _norm_caption(gen) == _norm_caption(c) else 0.0
            bl += bleu4(ref_toks, gen_toks)
            nr += recall(gen, c)
            ft += 1.0 if (gen_toks and ref_toks and gen_toks[0] == ref_toks[0]) else 0.0
            mm_part += recall(gen_mm, caps[partner[i]])  # mismatch gen vs its partner cap
            if i < 5:
                samples.append((S, T, scale, c, gen, gen_mm, caps[partner[i]],
                                none_gen[i], text_gen[i]))
        N = len(caps)
        print(f"  {S:>3} {T:>3} {scale:>6} {100*em/N:>7.1f} {bl/N:>6.3f} "
              f"{100*nr/N:>6.1f} {100*ft/N:>7.1f} {100*mm_part/N:>11.1f}")
    print("\n--- qualitative (caption | text | inject | mismatch→partner | none) ---")
    for S, T, sc, c, g, gmm, pcap, gn, gt in samples[:10]:
        print(f"  [{S},{T},{sc}]")
        print(f"    CAP     : {c}")
        print(f"    text    : {gt[:70]!r}")
        print(f"    inject  : {g[:70]!r}")
        print(f"    mismatch: {gmm[:70]!r}   (partner: {pcap[:50]!r})")
        print(f"    none    : {gn[:70]!r}")
    json.dump([{"S": S, "T": T, "scale": sc, "caption": c, "inject": g,
                "mismatch": gmm, "partner_caption": pcap, "none": gn, "text": gt}
               for S, T, sc, c, g, gmm, pcap, gn, gt in samples],
              open("scratch_eval/prompt_transfer_gen_samples.json", "w"), indent=1)


if __name__ == "__main__":
    main()
