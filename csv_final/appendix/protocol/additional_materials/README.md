# Additional materials for Method writing

Answers the six requests in `method_additional_materials_ko.md`. Files are copied
with role-folders (not original tree) — each entry below gives the **original repo
path** and whether it is the **final-run** file. All reflect the final ReLATE run
(PAL token-level, K=512) used for Table 1/2 unless noted. Nothing was re-run to
produce this; these are the committed source + configs.

---

## 1. Final run config  → `config/`

| file | original path | role |
|---|---|---|
| `token_k512.yaml` | `configs/pal/vitl_roberta/token_k512.yaml` | **final-run** PAL config (overrides) |
| `default.yaml` | `configs/default.yaml` | base config it `!include`s |
| `command.txt` | — | exact training command (seed 42; 44/123 change only `--seed`) |

**Merged/effective settings** (default ← token_k512 override; verified):

| knob | value | source |
|---|---|---|
| `num_anchors` (K) | **512** | token_k512 |
| `pool_temperature` (CAP τ) | **0.03** | token_k512 |
| `clip_loss.temperature` | **0.05** | token_k512 |
| `token_level` | **true** | token_k512 |
| `layer_img / layer_txt` | **23 / 24** (pinned; mutual-kNN selection skipped) | token_k512 |
| `projector_dim` | **0** (projection-free) | token_k512 |
| `structure_lambda` | **0** (structure-reg OFF) | token_k512 |
| `topk` / `sim_exponent` / `fix_anchors` | **not set → None / 1.0 / False** (all no-op; standard learnable PAL) | pal.py defaults |
| `mixup_alpha` | **0.0** (FuseMix OFF) | default |
| `drop_duplicates` / `n_dup_samples` | **true / 1** | default |
| `text_max_length` | **unset → no truncation** | default (commented) |
| `batch_size` (train / feature-extract) | **4096 / 64** | token_k512 |
| optimizer / sched / lr | AdamW / CosineAnnealingLR / **LR-finder** | default |
| early stopping | on, patience **200**, best-val restored | default |

**Caption-per-image (the 414K-vs-82K question).** `drop_duplicates=true` +
`n_dup_samples=1` ⇒ `df.groupby("image_path").cumcount() < 1` keeps **only the
first caption per image**. So the final run trains on **82,783 image–caption pairs
(1 caption/image)**, NOT all ~414K captions. (The 414K is the full caption cache;
the trainer dedups it to 82,783 before training — `prepare_features`,
`alignment_trainer.py:672-695,925-945`.) COCO = `train2014`, 82,783 images.

---

## 2. Image encoder / feature-extraction boundary  → `backbones/vision_models.py`

Original: `src/models/backbones/vision_models.py` (`load_lvm` + the DINOv2
feature-extractor wrapper). **Verified facts:**

- The wrapper returns, per block, the **full token sequence** at node
  `blocks.{i}.add_1` (residual-add output). DINOv2 ViT-L has `num_prefix_tokens=1`
  (one CLS/global token, **no registers**).
- `FeatureStore.get_image_features(pool="none")` stores that sequence **as-is, with
  the CLS token kept**: the COCO-train image cache is `(82783, 257, 1024)` =
  **256 patches + 1 CLS** (verified). No prefix stripping at extraction.
- `PALAlignmentLayer` token-path does **not** strip the prefix either
  (`pal.py` forward). So **training + zero-shot-cls + retrieval run CAP over the
  full 257-token sequence (CLS + patches)**.
- **Only dense tasks strip it**: seg/grounding `get_patch_features` drops the first
  `n_prefix=1` token → patch-only (256). (`zero_shot_segmentation.py`,
  `grounding.py`.)

⇒ For the paper: the image side of **alignment/training/cls/rt is the full token
sequence including the global (CLS) token**, not patches-only. "layer 23" = DINOv2
block-23 output. Patch-only applies to seg/grounding dense decoding.

---

## 3. Text encoder / tokenizer / dataset tokenization  → `backbones/text_models.py`, `datasets/`

Original: `src/models/backbones/text_models.py` (`load_llm`, `load_tokenizer`),
`src/datasets/coco_dataset.py` + `image_text_dataset.py` (`apply_tokenizer`).
**Verified facts** (`coco_dataset.py:apply_tokenizer`):

```python
self.tokens = self.tokenizer(captions, padding="longest",
                             truncation=max_length is not None,  # max_length=None → no truncation
                             max_length=max_length, return_tensors="pt")
```

- **Special tokens KEPT** (`add_special_tokens` not passed → HF default `True`:
  RoBERTa `<s>…</s>`). There is **no** special-token-removal path.
- Padding = `"longest"` (dynamic per-batch max). **Truncation OFF in the final run**
  (`text_max_length` unset) — captions are used in full.
- `attention_mask` comes straight from the tokenizer (1 = real token incl. special,
  0 = padding); the **same tokenization** feeds both the token-feature extraction and
  the mask (the mask is the tokenizer's `attention_mask`, re-derivable identically).
- ASP consumes this mask: padding positions get `-inf` before the token-softmax, so
  the "valid token set" = all non-pad tokens **including** the special tokens.

⇒ For the paper: the effective text token set is all non-pad tokens (special tokens
included), no truncation; the ASP softmax excludes only padding.

---

## 4. Alignment base class  → `alignment/base_alignment_layer.py` (+ `alignment_factory.py`)

Original: `src/models/alignment/base_alignment_layer.py`, `alignment_factory.py`.
**Verified facts:** `BaseAlignmentLayer(ABC, nn.Module)` holds only `input_dim` and
the abstract `forward` / `reduce_for_structure_reg` — it creates **no trainable
submodules**. `AlignmentFactory` only registers/builds by `class_name`; it adds no
modules and changes no settings. `CLIPLoss.temperature` is a plain float (not an
`nn.Parameter`; `CLIPLoss` has no `logit_scale`).

⇒ For the main PAL run (`projector_dim=0`) the **only optimized parameters are the
two anchor matrices** `alignment_image.anchors`, `alignment_text.anchors`
(K×D each). Encoders frozen; no trainable temperature. "Only the anchors are
optimized" is exact.

---

## 5. ReferItGame evaluation path  → `evaluation/run_grounding_referit_refcocog_ms.sh`

The reviewer noted `grounding_refcoco.py`'s `VARIANT_SPLITS` lists only
refcoco/+/g. **Resolution:** ReferItGame is evaluated by the **same**
`grounding_refcoco.py` via its **generic JSONL loader** (`load_items`), not a
dataset-specific branch. `VARIANT_SPLITS` is only a default-splits lookup — when
`--splits` is passed explicitly it is never consulted, so `--variants referit` works:

```bash
python -m src.evaluation.grounding_refcoco \
  --config_path configs/pal/vitl_roberta/token_k512.yaml --ckpt <ckpt> \
  --method anchor_codebook --variants referit --splits val test \
  --ann-dir data/referit --image-root data/referit/images --text-strategy raw \
  --out_csv scratch_eval/grounding_referit_<...>.csv
```

- **Annotations**: `data/referit/referit_{val,test}.jsonl`, same one-expression-per-
  line JSONL schema as RefCOCOg. Example (test, 65,193 expressions):
  `{"variant":"referit","split":"test","image_id":19135,"file_name":"19135.jpg","bbox":[x,y,w,h],"sent":"sky"}`
- **Scoring is identical to Flickr30k/RefCOCOg**: per-patch `anchor_codebook`
  descriptor · phrase profile → cosine map → bilinear upsample to (H,W) → argmax
  pixel → hit if inside the GT box (pointing game). Only the dataset/loader differs,
  not the dense scoring/upsampling. test split = held-out; the final numbers use the
  **test** split row.
- Runner: `run_grounding_referit_refcocog_ms.sh` (original repo root) drives
  ReferItGame + RefCOCOg for seeds 44/123; seed 42 was the base run.

⇒ The common dense-scoring equation applies to all three grounding datasets
unchanged; ReferItGame differs only in its annotation source (`data/referit/*.jsonl`).

---

## Not included (per the note)
No re-runs, no full feature caches / dataset images / checkpoints, no baseline
implementations, no pathology code. Optimizer/LR/validation-split/prompt-list/
hardware specifics are left for the Experimental-Setup pass.
