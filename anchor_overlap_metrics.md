# Anchor overlap metrics: hard/soft × Dice/Jaccard

Reference spec for measuring how much two anchor activation profiles share
their support. Written to be implemented from scratch on another machine: the
definitions, the exact algebraic relations between the four variants, the
input contract, a tested reference implementation, acceptance tests, and the
pitfalls that produce wrong numbers silently.

Scope: profile-level overlap between a **pair of (N, K) anchor activation
matrices** -- typically the image-side and text-side PAL profiles of the same
N samples. Everything below is per-row; aggregate afterwards.

Not in scope: the SICAP segmentation Dice in
`scripts/vlm_baselines/sicap_seg_zs.py:137`. That is pixel overlap between a
predicted and a ground-truth mask, shares only the name, and has a different
aggregation problem (see §10).


## 1. Definitions

Let `a, b` be two activation profiles over the same K anchors, and let
`A = topk(a, k)`, `B = topk(b, k)` be their top-k index sets with
`i = |A ∩ B|`.

| | Dice (a.k.a. Sørensen–Dice, F1) | Jaccard (a.k.a. IoU) |
|---|---|---|
| **hard** (set membership) | `2i / (|A| + |B|)` | `i / (|A| + |B| - i)` |
| **soft** (magnitude-weighted) | `2·Σ min(a,b) / (Σa + Σb)` | `Σ min(a,b) / Σ max(a,b)` |

All four live in `[0, 1]`, provided the soft pair is fed **non-negative**
vectors (§5).

Naming note, because our existing code uses none of these four names:

| our existing name | this spec's name |
|---|---|
| `topk_overlap_ratio` ("hard overlap", "discrete overlap") | hard Dice |
| `cross_modal_overlap`, `cat_overlap`, "missed-token Jaccard" | hard Jaccard |
| `histogram_intersection` | soft Dice (L1-normalised) |
| `weighted_jaccard` | soft Jaccard (un-normalised) |


## 2. The identities — you only ever need two numbers

**(a) With equal-size top-k sets, hard Dice *is* the hard overlap ratio.**
`|A| = |B| = k`, so the denominator is `2k` and the 2 cancels:

```
hard_dice = 2i / 2k = i / k
```

So a metric reported as "fraction of the top-k that is shared" is already a
Dice coefficient. There is nothing extra to implement.

**(b) Dice and Jaccard are an exact monotone reparametrisation of each other.**

```
J = D / (2 - D)        D = 2J / (1 + J)
```

For the hard pair this needs `|A| = |B|`. For the soft pair it holds for **any
non-negative** `a, b`, normalised or not, because `max + min = a + b`
elementwise, hence `Σmax = Σa + Σb - Σmin`:

```
D/(2-D) = (2Σmin/T) / (2 - 2Σmin/T)   with T = Σa + Σb
        = Σmin / (T - Σmin)
        = Σmin / Σmax
        = J                                               ∎
```

Consequence: Dice and Jaccard **induce the identical ranking of pairs** and
carry the identical information. Reporting both is reporting one number twice.
Only the scale differs — Jaccard compresses the mid-range:

| shared anchors (k=10) | hard Dice | hard Jaccard |
|---|---|---|
| 1 | 0.100 | 0.053 |
| 3 | 0.300 | 0.176 |
| 5 | 0.500 | 0.333 |
| 7 | 0.700 | 0.538 |
| 9 | 0.900 | 0.818 |
| 10 | 1.000 | 1.000 |

**(c) L1-normalised soft Dice is exactly the histogram intersection.**
If `Σa = Σb = 1` then `T = 2` and `soft_dice = 2Σmin/2 = Σmin`.

**So the whole 2×2 collapses to two independent quantities:** the integer `i`
(hard) and the real `Σmin` (soft). Pick one presentation of each.

**(d) Chance level.** For independent random profiles, `i` is hypergeometric
with mean `k²/K`, so

```
E[hard_dice] = k / K        (exact)
```

Verified at K=512 over 20,000 pairs: k=5 → 0.0099 (theory 0.0098), k=10 →
0.0191 (0.0195), k=20 → 0.0396 (0.0391), k=50 → 0.0974 (0.0977). The matching
formula for hard Jaccard is only approximate (Jensen: `E[i/(2k-i)] ≠
E[i]/(2k-E[i])`), which is one more reason to report Dice.

**Always report the chance level next to the metric.** `hard_dice = 0.19` at
k=10, K=512 is ~10× chance; the same 0.19 at k=50 is ~2× chance. The raw value
alone is uninterpretable.


## 3. When the conversions break: unequal set sizes

Everything in §2(a)-(b) for the hard pair assumes `|A| = |B|`. The moment the
two sets have different sizes, the four quantities genuinely diverge and
"hard overlap ratio" stops being well-defined (`i/k` — which k?).

This happens whenever the support is **thresholded** rather than top-k'd
(keep anchors with activation > τ), when comparing a top-5 against a top-50,
or when the sets are not anchors at all but derived labels (COCO categories
per anchor, caption content words).

Worked example, `A ⊂ B`, `|A| = 5`, `|B| = 50`, `i = 5`:

| quantity | value | note |
|---|---|---|
| Dice `2i/(|A|+|B|)` | **0.182** | symmetric; = harmonic mean of prec & rec = F1 |
| Jaccard `i/(|A|+|B|-i)` | 0.100 | symmetric, stricter |
| overlap coefficient `i/min(|A|,|B|)` | **1.000** | subset scores perfect |
| precision `i/|A|` | 1.000 | asymmetric |
| recall `i/|B|` | 0.100 | asymmetric |

Three different defensible "overlaps" spanning 0.10–1.00 on the same sets. If
you threshold instead of top-k, **state which one you used** — and prefer
Dice, since it is the only symmetric choice that still penalises a size
mismatch (the overlap coefficient does not, and precision/recall are not
symmetric so they are not overlap measures at all).


## 4. What is *not* one of these

`PROJECT_LOG.md`'s "attention overlap increases with K: 0.682 → 0.671 →
0.723" is the **pairwise cosine similarity of anchor attention maps**, not a
set overlap. It is neither a Dice nor a Jaccard and must not be put in the
same table or converted with §2(b). Same for
`anchor_cross_modal_consistency.py`'s fourth metric, `cosine_similarity` on
profiles. Cosine is a direction comparison; Dice/Jaccard are support
comparisons. Keep them in separate columns.


## 5. Input contract: what a PAL profile actually is

From `src/models/alignment/pal.py`, forward returns an **L2-normalised**
`(B, K)` profile. With the paper config
(`configs/pal/uni_pubmedbert/token_k512_pathcap.yaml`: no `topk`, no
`sim_exponent`), `_postprocess` is `F.normalize(profile, dim=-1)` only — **no
clamp**. Entries are attention-weighted cosine similarities, so they are
signed in general.

Measured on CPU with random init, K=512, D=1024 (`pool_temperature=0.05`):

| path | entry range | % negative | ‖p‖₂ | Σp |
|---|---|---|---|---|
| CAP, token `(B,T,D)`, T=256 | 0.023 … 0.068 | **0.0 %** | 1.0 | ≈ 22.4 |
| CLS, 2D `(B,D)` | −0.168 … 0.179 | **49.9 %** | 1.0 | ≈ 0.68 |

Two consequences for the implementation:

1. **Clamp negatives to 0 before any soft metric.** `Σmin/Σmax` is only a
   Jaccard on non-negative vectors. On signed input it silently leaves
   `[0,1]`: a verified example gives `soft_dice = -0.778`,
   `soft_jaccard = -0.280`. The hard pair is sign-blind and unaffected
   (same example: hard Dice 0.667, hard Jaccard 0.500). The CAP path happens
   to come out all-positive, but nothing in the code guarantees it and the
   CLS path is ~50 % negative — so clamp unconditionally rather than relying
   on the path.
2. **Σp is not 1.** The profile is L2-normalised, so `soft_dice` computed
   straight off it is *not* the histogram intersection, and the two sides of
   a pair have different masses. Decide once whether to L1-normalise after
   truncation, and record the choice; it changes the value (it does not
   change §2(b), which holds either way).

> The two existing soft implementations disagree on exactly this:
> `histogram_intersection` L1-normalises after truncating,
> `weighted_jaccard` does not. That is why their values are not related by
> `J = D/(2-D)` — not a failure of the identity, but a comparison of two
> different soft-Dice definitions. Do not mix them.


## 6. Reference implementation

Tested; see §7 for the acceptance output it must reproduce.

```python
"""Hard/soft x Dice/Jaccard overlap between anchor activation profiles.

Input: two (N, K) float tensors of anchor activations.
Output: four (N,) tensors, nan where the metric is undefined.
"""
from __future__ import annotations

import torch


# -- preprocessing -------------------------------------------------------
def topk_mask(P: torch.Tensor, k: int) -> torch.Tensor:
    """(N, K) -> (N, K) bool, True on each row's top-k entries."""
    idx = P.topk(k, dim=-1).indices
    return torch.zeros_like(P, dtype=torch.bool).scatter_(-1, idx, True)


def prep_soft(P: torch.Tensor, k: int, clamp: bool = True,
              l1: bool = True) -> torch.Tensor:
    """(N, K) -> top-k truncated, clamped at 0, L1-normalised.

    clamp: PAL's CLS path emits signed cosines (~50% negative); Sum min/max
           is a Jaccard only on non-negative vectors, so clamp first.
    l1:    normalise each row's truncated mass to 1, which makes soft_dice
           the histogram intersection. Turn it off only to reproduce
           STRUCTURE's weighted_jaccard, which skips it.
    """
    Q = torch.where(topk_mask(P, k), P, torch.zeros_like(P))
    if clamp:
        Q = Q.clamp(min=0)
    if l1:
        s = Q.sum(-1, keepdim=True)
        Q = torch.where(s > 0, Q / s.clamp(min=torch.finfo(Q.dtype).tiny), Q)
    return Q


# -- the four metrics ----------------------------------------------------
def hard_overlap(A: torch.Tensor, B: torch.Tensor, k: int):
    """(hard_dice, hard_jaccard), each (N,).

    With equal-size top-k sets hard_dice reduces to |A n B| / k, i.e. exactly
    STRUCTURE's topk_overlap_ratio.
    """
    MA, MB = topk_mask(A, k), topk_mask(B, k)
    inter = (MA & MB).sum(-1).float()
    na, nb = MA.sum(-1).float(), MB.sum(-1).float()
    return 2 * inter / (na + nb), inter / (na + nb - inter)


def soft_overlap(A: torch.Tensor, B: torch.Tensor, k: int, **prep):
    """(soft_dice, soft_jaccard), each (N,); nan where undefined."""
    a, b = prep_soft(A, k, **prep), prep_soft(B, k, **prep)
    smin = torch.minimum(a, b).sum(-1)
    smax = torch.maximum(a, b).sum(-1)
    tot = a.sum(-1) + b.sum(-1)
    nan = float("nan")
    dice = torch.where(tot > 0, 2 * smin / tot, torch.full_like(tot, nan))
    jacc = torch.where(smax > 0, smin / smax, torch.full_like(smax, nan))
    return dice, jacc


def all_four(A: torch.Tensor, B: torch.Tensor, k: int, **prep) -> dict:
    hd, hj = hard_overlap(A, B, k)
    sd, sj = soft_overlap(A, B, k, **prep)
    return {"hard_dice": hd, "hard_jaccard": hj,
            "soft_dice": sd, "soft_jaccard": sj}


# -- conversions (equal-size sets / non-negative soft input) -------------
def dice_to_jaccard(d):  return d / (2 - d)
def jaccard_to_dice(j):  return 2 * j / (1 + j)
```

Notes on the choices:

- Masks, not sorted index lists, so the hard pair is one fused boolean AND
  and works batched on GPU. `O(N·K)` memory, no Python loop over N — the
  existing implementations all loop per anchor or per sample and are the
  slow part of those scripts.
- `|A|`, `|B|` are recomputed from the masks rather than assumed `= k`, so
  the same function stays correct if you later switch to thresholding (§3).
- Undefined cases return `nan`, never a filled-in 0.0 or 1.0, so they show up
  in a `nanmean` count instead of biasing the mean. (STRUCTURE's
  `weighted_jaccard` returns `0.0` when the denominator underflows, which is
  indistinguishable from a genuine zero overlap.)


## 7. Acceptance tests

Synthetic shared-support profiles, `N=2000, K=512, k=10`, seed 0,
`A = base + 0.5·U`, `B = base + 0.5·U'`, `base ~ U(0,1)`:

```
hard_dice     min=0.0000 max=0.6000 mean=0.1891 nan=0
hard_jaccard  min=0.0000 max=0.4286 mean=0.1088 nan=0
soft_dice     min=0.0000 max=0.5969 mean=0.1875 nan=0
soft_jaccard  min=0.0000 max=0.4254 mean=0.1078 nan=0

identity A: max |hard_dice - i/k|                       = 0.0
identity B: max |hard_jaccard - D/(2-D)|                = 3.0e-08
identity C: max |soft_jaccard - SD/(2-SD)|              = 6.0e-08
identity D: max |soft_dice - histogram_intersection|    = 6.0e-08
```

Checks that must also pass:

- `l1=False` changes the soft values but identity C still holds to 6e-08.
- Signed input, `clamp=False`: soft values can fall outside `[0,1]`
  (verified: −0.778 / −0.280). With `clamp=True` they are in `[0,1]` or nan.
- All-zero profile vs all-zero profile: soft → `nan`, but **hard → 1.0**
  (pitfall 3).


## 8. Protocol knobs that change the number

Fix and record every one of these; each silently changes the result.

1. **k.** Report a sweep, not one value. At K=512, k=5/10/20/50 have chance
   levels 0.010/0.020/0.039/0.098, so the *same* measured value means
   different things. The matched-minus-mismatched gap is the quantity of
   interest, not the absolute level.
2. **L1 normalisation after truncation** (§5.2). Changes soft values.
3. **Clamp** (§5.1). Mandatory for the soft pair.
4. **Truncate-then-normalise order.** Normalising the full profile first and
   truncating after gives different masses. The reference implementation
   truncates first, matching both existing implementations.
5. **Mismatched baseline.** `compute_consistency` draws `num_negatives=5`
   random non-matching partners per sample with `seed=42`. The negatives
   count and seed belong in the caption; a matched-only number is
   uninterpretable without them.
6. **Which profiles.** Image-vs-text of the same sample (cross-modal
   consistency) is a different question from image-vs-image of two samples
   (anchor reuse across samples). Both are "anchor overlap"; say which.


## 9. Pitfalls (all verified)

1. **Hard overlap on dead/zero profiles reads 1.0.** `topk` on an all-zero
   row returns indices `0..k-1` by tie-break, so two dead profiles share a
   "perfect" top-k. Measured: `hard_dice = 1.0` where both soft metrics
   correctly return `nan`. At K=512 the trained models carry dead anchors
   (123/512 at fixed τ, 346/512 with learnable τ, per `PROJECT_LOG.md`), so
   this is not hypothetical. **Guard:** require each row to have at least k
   strictly positive entries, and report how many rows were dropped.
2. **Ties generally.** Any plateau in the profile makes the top-k set
   index-order dependent and therefore arbitrary. Same guard.
3. **Mixing the two soft definitions.** §5's note. Values from
   `histogram_intersection` and `weighted_jaccard` are not comparable and not
   related by `J = D/(2-D)`.
4. **Signed input.** §5.1.
5. **Unequal set sizes.** §3. Also means a previously reported Jaccard on
   unequal-size sets cannot be converted to Dice after the fact.
6. **Reporting Dice and Jaccard as two findings.** §2(b) — one number twice.


## 10. Where the existing implementations live

Nothing in `PAL_working` computes anchor overlap: the `viz/` scripts were
dropped in the refactor ("standalone interpretability / paper-figure scripts,
never imported by the pipeline", CLAUDE.md). The only `Dice` here is
`scripts/vlm_baselines/sicap_seg_zs.py:137`, segmentation pixel overlap.

`~/STRUCTURE/scripts/viz/anchor_cross_modal_consistency.py` — matched vs
mismatched image/text profiles, cache-driven, numpy/scipy/matplotlib only
(so it ports as-is):

| line | function | this spec |
|---|---|---|
| 39 | `weighted_jaccard` | soft Jaccard, **no** L1 |
| 55 | `histogram_intersection` | soft Dice, L1 |
| 72 | `topk_overlap_ratio` | hard Dice |
| 78 | `cosine_similarity` | not an overlap (§4) |
| 88 | `compute_consistency` | `num_negatives=5`, `seed=42`, `top_k=5` |

Its usage line wants `results/anchor_stats_flickr_cache.pkl`, which **is not
on disk** — regenerate profiles first (`compute_coco_profiles.py` in the same
directory).

`~/STRUCTURE/scripts/viz/anchor_pair_finder.py` — `jaccard` (:85) on caption
content words (**unequal sizes**), `shared_top_anchors` (:99) returns the raw
count `i`. Imports `src.alignment`, `src.core.src.utils.loader`,
`src.models.text.models`, none of which exist in `PAL_working` any more
(now `src/models/alignment`, `src/models/backbones/text_models.py`).

`~/bridge-anchors/` — all hard Jaccard:

| file | sets | equal size? |
|---|---|---|
| `src/eval/anchor_analysis.py:81-88` | paired anchors' top-k NN indices | yes (`top_k`) |
| `scripts/analysis/run_anchor_analysis.py:238-295` | COCO category / supercategory | **no** |
| `scripts/analysis/run_lb_analysis.py:129-170` | same, λ sweep | **no** |
| `scripts/analyze_hard_route.py:392-478` | top-16 attending patches | yes |

The scripts behind `PROJECT_LOG.md`'s attention-overlap-vs-K and
`experiments/exp_attention_analysis/`, `exp_hard_route/` are gone from both
the worktree and all three commits — those numbers cannot be reproduced from
this repo.


## 11. Which previously reported numbers are convertible

| source | reported | equal size? | Dice |
|---|---|---|---|
| hard-route missed tokens | Jaccard 0.069 | yes (top-16) | **0.129** |
| COCO category overlap, K=128 s42 | Jaccard 0.225 (median 0.216) | **no** | not convertible |
| COCO supercategory overlap | Jaccard 0.703 (median 0.727) | **no** | not convertible |
| attention overlap vs K | 0.682 / 0.671 / 0.723 | n/a — cosine | not a Dice (§4) |

The two COCO rows need recomputation from the neighbour sets if a Dice is
wanted; `|A| ≠ |B|` there because anchors have differing numbers of
categories.


## 12. Recommended reporting

Report **one hard and one soft** number, both as Dice, both with the chance
level and the k sweep:

```
hard Dice  = |topk(a) n topk(b)| / k            chance = k/K
soft Dice  = 2 Sum min(a,b) / (Sum a + Sum b)   on clamped, L1-normalised top-k
```

and state in the caption: k, K, clamp, L1, the matched/mismatched negatives
count and seed, and the dropped-row count from pitfall 1. Add
`J = D/(2-D)` as a footnote if a reviewer expects Jaccard; do not spend a
column on it.
