# Anchor overlap — method & protocol

Accompanies `anchor_overlap_pal_k512_3seed.csv`. Documents how the top-k anchors
are selected and how the four overlap metrics (hard/soft × Dice/Jaccard) are
computed. Full reference spec: `anchor_overlap_metrics.md` (repo root). Implementation:
`scratchpad/anchor_overlap.py` (acceptance-tested against the spec §7).

---

## 1. What is measured

How much the **image-side** and **text-side** PAL anchor profiles of the *same*
sample share their top-k anchor support — i.e. whether an image and its caption
light up the *same* anchors. "matched" = (image, its own caption); "mismatched" =
(image, a random non-matching caption). The quantity of interest is the
**matched − mismatched gap**, reported next to the chance level.

## 2. The anchor profile

For PAL token-level ASP (CAP), one sample maps its token set to a K-dim profile
`r ∈ ℝ^K` (K = 512), `src/models/alignment/pal.py`:

```
S[t,k] = cos( token_t , anchor_k )          # token–anchor cosine,  (T, K)
α      = softmax over t of ( S / τ )        # per-anchor attention over tokens, τ = 0.03
r[k]   = Σ_t  α[t,k] · S[t,k]               # attention-weighted aggregate cosine, (K,)
r      = r / ‖r‖₂                           # L2-normalised
```

`r[k]` is the **activation of anchor k** for this sample: high ⇔ the sample's
tokens align strongly (with concentrated attention) to anchor k. Image and text
profiles are computed independently, each in the shared K-anchor space.

## 3. Top-k anchor selection

**Criterion: the k anchors with the largest profile value** (highest activation),
per sample, per modality.

```
A = indices of topk(r_image, k)             # image's k most-activated anchors
B = indices of topk(r_text,  k)             # text's  k most-activated anchors
```

- Fixed count `k`, not a threshold ⇒ `|A| = |B| = k` always.
- L2-normalisation is a positive rescale, so it does **not** change the ranking;
  top-k is identical before/after it.
- **Guard (spec §9.1):** a row is used only if it has ≥ k strictly positive
  entries (a `topk` on an all-zero / tied row returns arbitrary indices and reads
  as a false "perfect" overlap). The CAP path is all-positive, so 0 rows were
  dropped here; the guard is kept for safety and the drop count is recorded.

## 4. The four metrics

Let `a, b` be the two profiles, `A, B` their top-k index sets, `i = |A ∩ B|`.

| | Dice (Sørensen–Dice / F1) | Jaccard (IoU) |
|---|---|---|
| **hard** (set membership) | `2i / (|A|+|B|)`  → `i/k` when `|A|=|B|=k` | `i / (|A|+|B|−i)` |
| **soft** (magnitude-weighted) | `2·Σ min(a,b) / (Σa + Σb)` | `Σ min(a,b) / Σ max(a,b)` |

- **hard** uses only set membership of the top-k (sign-blind).
- **soft** uses the actual values *at the top-k positions*, after:
  1. **clamp** negatives to 0 (`Σmin/Σmax` is a Jaccard only on non-negative
     vectors; the CAP path is positive but the CLS path is ~50 % negative, so
     clamp unconditionally), then
  2. **L1-normalise** each truncated row to sum 1 (makes soft Dice the histogram
     intersection). Truncate-then-normalise order.

All four lie in `[0, 1]` on non-negative input.

## 5. Identities (why Dice is the headline)

Dice and Jaccard are an exact monotone reparametrisation and carry identical
information (identical ranking of pairs):

```
J = D / (2 − D)            D = 2J / (1 + J)
```

holds per pair for the hard pair (when `|A|=|B|`) and for the soft pair (any
non-negative input). **So we report one hard + one soft number, both as Dice,**
with Jaccard columns included for completeness only.

Caveat: this is a **per-pair** identity. The *mean* Jaccard ≠ `D̄/(2−D̄)` of the
mean Dice (Jensen's inequality), so the Jaccard columns in the CSV are aggregated
from per-pair Jaccards, not converted from the mean Dice.

## 6. Chance level

For independent random profiles the top-k intersection is hypergeometric with
mean `k²/K`, giving the exact hard-Dice chance:

```
E[hard_dice] = k / K
```

(k = 1/5/10/20/50 at K=512 → 0.0020 / 0.0098 / 0.0195 / 0.0391 / 0.0977). The raw
value is uninterpretable without it — always reported in the `chance` column.
(Jaccard chance ≈ `k/K / (2 − k/K)`, approximate due to Jensen.)

## 7. Protocol knobs (fixed & recorded)

| knob | value |
|---|---|
| model | PAL K=512 **token-level ASP** (CAP), `configs/pal/vitl_roberta/token_k512.yaml`, temp τ=0.03 |
| encoders / layers | DINOv2 ViT-L (L23) ⇄ RoBERTa-large (L24), both frozen |
| seeds | 42 / 44 / 123 (seed42 = migrated `polished-firefly-177`) — report mean ± std |
| datasets | Flickr30k **test** (1000 img × 5 cap = 5000) · COCO **Karpathy test** (5000 img, 25010 cap) |
| profiles compared | image vs text of the **same sample** (cross-modal consistency), caption-level matched |
| k sweep | 1, 5, 10, 20, 50 |
| mismatched baseline | `num_negatives = 5` random non-matching partners, `seed = 42` |
| soft prep | clamp = True, L1 = True, truncate-then-normalise |
| guard | ≥ k strictly positive entries per row (dropped-row count recorded; 0 here) |

Features are the exact retrieval-eval caches (`results/features/*-eval-none_layer-*`,
stored with `allow_image_dedup=False` so image/text rows are 1:1 caption-aligned),
so these are the same samples/features as the Table-1 retrieval numbers.

## 8. Result summary (3-seed mean, matched vs mismatched)

| dataset | k | hard Dice matched | mismatched | chance |
|---|---|---|---|---|
| COCO | 1 | 0.455 | 0.009 | 0.0020 |
| COCO | 5 | 0.442 | 0.019 | 0.0098 |
| Flickr30k | 1 | 0.279 | 0.012 | 0.0020 |
| Flickr30k | 5 | 0.368 | 0.038 | 0.0098 |

Matched pairs share ~28–46 % of their top anchors vs ~1–4 % for random pairs
(≈45×–230× chance at small k): PAL anchors encode a **modality-shared** support.
Full sweep × all four metrics in `anchor_overlap_pal_k512_3seed.csv`; per-seed
values in `scratchpad/anchor_overlap_raw.csv`.
