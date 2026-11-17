# Supplementary setup — remaining items (non-pathology)

Answers `supplementary_setup_remaining_materials_ko.md` **minus §1 Pathology**
(pathology code/data are not in this repo). All verified from code/config/data.

## §1 Fixed K=82,783 ASIF — token-level Mean/Max/ASP → `asif_token_82k/`
The token-level 82K run does **NOT** reuse the K=512 trick values. Actual settings
(`fixed_{asp,mean,max}_trick_k82783.yaml`):
- `num_anchors = 82783`, `fix_anchors = true` (frozen), `token_level = true`
- **`topk = 800`**, **`sim_exponent = 8.0`**, `pool_temperature = 0.03`
- `pool_method` = `cap` (ASP) / `mean` / `max` (the three cells)
- batch 64 (train) / 16 (eval) — token (B,T,82783) is huge
- **Anchor construction**: all **82,783 COCO-train images'** pooled embeddings installed
  as fixed, data-paired anchors (`PALAlignmentLayer.set_anchors_from_data`, ASIF-style:
  image-anchor-k and text-anchor-k are a real (image,caption) pair), then frozen.
- `_postprocess` order: topk(800) → `clamp(≥0).pow(8.0)` → L2-norm.
- (Contrast: the matched-K=512 fixed cell uses topk=512 — do **not** substitute it here.)

## §1 Grounding annotation sources
- **RefCOCOg = UMD split** (confirmed by counts): val **4,896** expr / 1,300 imgs,
  test **9,602** expr / 2,600 imgs — exactly the UMD (Nagaraja et al. 2016) split
  (the Google split has no public test set). JSONL `data/refcoco/refcocog_{val,test}.jsonl`.
- **ReferItGame** = RefCLEF (SAIAPR TC-12 images), Berkeley split; test = **65,193**
  expressions (`data/referit/referit_test.jsonl`, images `data/referit/images/`).
  ⚠NEEDS-AUTHOR: the exact redistribution source/release of the pre-built JSONL — the
  build script (`scratchpad/build_refcoco_anns.py`, which converted the jxu124 parquet
  mirrors) has been removed from the repo. The JSONL schema/loader is in
  `../../grounding_refcoco.py`.

## §1 Encoder diversity — ViT-B / all-mpnet-base-v2 selected layers
**layer_img = 11, layer_txt = 12** (ViT-B DINOv2 block 11 × MPNet layer 12). Verified
from the (11,12) checkpoint dirs for this encoder pair
(`...mpnet_base_v2-vit_base_patch14_dinov2...-(11, 12)_nan_seed42/`). Fills the one
missing layer value; the other five combos' layers are already in the main README.

## §2 110K expansion — exact counts & construction
- Source: **full COCO2017 train** = **569,709** image–caption pairs / **113,880 unique
  images**, minus the **5,000** Karpathy-test COCO ids (`data/COCO/karpathy_test_ids.json`)
  to avoid train/test overlap. `data_utils.py` "coco2017" branch (filters by basename id).
- So the "~110K" point = **113,880 images** (= pairs after the standard 1-caption/image
  dedup). (Main general-domain run = COCO2014 / Karpathy-train = 82,783 images.)

## §2 Data-scaling subsets — nested?
`train_subset.py` sets `random_state = seed` per run, then
`torch.randperm(N)[:size]` (prepare_features). The pre-subsample code path is
size-independent, so for a fixed seed the permutation is identical and the subsets are
**nested prefixes** (smaller ⊆ larger) by construction. If exact nesting isn't being
emphasised, "**randomly sampled subsets using three seeds (42/44/123)**" is a safe and
accurate description.

## §2 MHA → `attn_pool.py`
`AttnPoolAlignmentLayer` (MAP): **1 learnable query**, **8 heads**, output **512**,
`mlp_ratio=4`, dropout 0. Manual multi-head attention (explicit Q·Kᵀ/√d → key-padding
mask → softmax → ·V), then `out_proj` + a residual MLP head (`pooled + mlp(ln(pooled))`,
512→2048→512). Init replicates `nn.MultiheadAttention` (single xavier on `[Wq;Wk;Wv]`,
zero in-proj & out-proj bias). Class copied here for the exact forward.

---

## Resolved by the author (per §3 of the request — no longer open)
- **GPU = NVIDIA Quadro RTX 8000** (default); wall-clock/VRAM/latency cost analysis is
  **dropped** (§4) — active param counts already in supplementary Table XII.
- **std = sample standard deviation** (the old `pstdev` helper is **not** used).
- **MAE pair excluded** from the six evaluated encoder combos (don't ask to include).
- **"CKA" → mutual-kNN**: a writing correction (layer selection is mutual-kNN).
- **FreezeAlign output dim = 512** (config/class), applied in the main text.
- Baseline LR: same range-test procedure already described; full LR list optional.

## Still ⚠NEEDS-AUTHOR (non-pathology)
- ReferItGame exact redistribution source/release (build script removed; see §1 above).

(Pathology §1 is the separate, larger gap — not in this repo.)
