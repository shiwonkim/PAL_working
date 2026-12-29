"""Stage 0b §15.1c — sample-composition audit (no generation, static).

Reproduces the dev-50 sampling and the text/image mismatch-partner assignments
exactly as prompt_transfer.py / image_inject.py build them, then reports:
  1. extraction mode + unique images/captions + source split
  2. how many mismatch pairs are SAME-image
  3. noun(content-word) overlap between each caption and its partner
Writes nothing; prints a block to paste into results §1.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.sample_audit
"""

from __future__ import annotations

import torch

from src.stage0.model_io import load_qwen_lm
from src.stage0.prompt_transfer import CACHE, DEVICE, dev_captions
from src.stage0.rt_pool_eval import content_words

N = 50


def main():
    model, tok = load_qwen_lm(DEVICE)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    first = df.groupby("image_path")["captions"].first()
    caps = dev_captions(tok, N)

    # image of each dev caption (first-caption map) -> same-image detection
    cap2img = {}
    for ip in first.index:
        cap2img[first[ip]] = ip
    img_of = [cap2img.get(c) for c in caps]

    # n = run_A token count - 1  (T_cap - 1)
    ns = [tok(c, return_tensors="pt")["input_ids"].shape[1] - 1 for c in caps]

    # --- text-path partner (prompt_transfer.py 286-300) ---
    g = torch.Generator().manual_seed(0)
    partner_txt = []
    for i, n in enumerate(ns):
        cand = [j for j in range(len(caps)) if j != i and ns[j] == n]
        if not cand:
            cand = [j for j in range(len(caps)) if j != i and ns[j] > n]
        if not cand:
            cand = [j for j in range(len(caps)) if j != i]
        j = cand[torch.randint(len(cand), (1,), generator=g).item()]
        partner_txt.append(j)

    # --- image-path partner (image_inject.py 114-116) ---
    g2 = torch.Generator().manual_seed(1)
    partner_img = [(i + 1 + int(torch.randint(len(caps) - 1, (1,), generator=g2))) % len(caps)
                   for i in range(len(caps))]

    def audit(partner, label):
        same_img = sum(1 for i, j in enumerate(partner) if img_of[i] is not None and img_of[i] == img_of[j])
        ov = []
        for i, j in enumerate(partner):
            c = content_words(caps[i])
            ov.append(len(c & content_words(caps[j])) / len(c) if c else 0.0)
        print(f"  [{label}] same-image pairs = {same_img}/{len(partner)} | "
              f"noun overlap mean={sum(ov)/len(ov):.3f} "
              f"max={max(ov):.3f} #pairs>0={sum(1 for x in ov if x>0)}")

    print(f"\n===== §15.1c sample audit =====")
    print(f"source split : {CACHE.split('/')[-1]}")
    print(f"extraction   : groupby(image_path).first() -> 1 caption/image, "
          f"seed=0 randperm, token∈[6,20]")
    print(f"dev set      : {len(caps)} captions / {len(set(img_of))} unique images "
          f"(1:1 = {len(caps)==len(set(img_of))})")
    audit(partner_txt, "text  §5")
    audit(partner_img, "image §14.4")

    # dev vs eval overlap (same seed, no exclusion)
    caps200 = dev_captions(tok, 200)
    inter = len(set(caps) & set(caps200))
    print(f"dev⊂eval?    : eval-200 contains {inter}/{len(caps)} of dev-50 "
          f"(spec §2 wants 0 — dev_captions is seed-fixed, no exclusion)")


if __name__ == "__main__":
    main()
