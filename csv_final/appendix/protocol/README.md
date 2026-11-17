# protocol/ — index & status

Everything gathered for the paper's **Method** and **Experimental Setup**: prose docs
(condensed explanations + snippets), the **actual source code / configs** they point
to, and the result CSVs. Start here.

## Documents (read these)

| doc | covers |
|---|---|
| `training_protocol.md` | How a PAL checkpoint is trained (6 steps + snippets + hyperparam table) |
| `eval_protocols.md` | How cls / rt / seg / gr are evaluated (per-task snippets + decode map) |
| `additional_materials/README.md` | **Method** deep-dive (`method_additional_materials_ko.md` §1–6): final config, image-token boundary (CLS incl.), tokenization, anchors-only training, ReferItGame path |
| `experimental_setup_materials/README.md` | **Experimental Setup** (`experimental_setup_materials_ko.md`): batch 1 (§2 layer-selection/LR/split, §3 task eval, §4 baselines+ablation) + batch 2 (§6 data-scaling, K/τ sweep, encoder-diversity, cost, qualitative) + software versions |
| `../anchor_overlap_methods.md` | Anchor-overlap metric (hard/soft Dice) method + its CSV |

## Source code / configs (copied, for exact reference)

- Flat in `protocol/`: `pal.py`, `clip_loss.py`, `alignment_trainer.py`, `feature_store.py`,
  `feature_spec.py`, `train.py`, `train_utils.py`, `eval.py`,
  `zero_shot_classifier.py`, `zero_shot_segmentation.py`, `grounding.py`, `grounding_refcoco.py`.
- `additional_materials/` : config/ (default + token_k512 + command), backbones/, datasets/,
  alignment/ (base + factory), evaluation/ (referit runner).
- `experimental_setup_materials/` : common_training/ (layer-selection, LR-finder, split,
  aggregation, software_versions), evaluation/ (prompts, retrieval), baselines/ (configs+classes+CSA scripts),
  ablation/ (ASIF/MHA/projector/K/τ configs), analysis/ (data_scaling, sweeps, encoder_diversity, cost, qualitative).

## Overall status

**✅ Done** — everything in the two checklists that is derivable from the repo
(code / configs / CSVs): Method §1–6, Experimental-Setup §1–4 and §6. Each is
organized above with source + notes, and verified facts (not just defaults).

**⬜ Absent from this repo (nothing to deliver)** — **§5 Pathology** (UNI/PubMedBERT,
CRC100K/SICAP/LC25000 code & data are not in this working copy).

**✅ Resolved by the author** (per `supplementary_setup_remaining_materials_ko.md` §3):
GPU = **NVIDIA Quadro RTX 8000**; std = **sample** (pstdev helper dropped); MAE pair
**excluded**; "CKA" → **mutual-kNN** (writing fix); FreezeAlign dim = 512; cost
wall-clock/VRAM analysis **dropped**. RefCOCOg = **UMD** split; ViT-B/MPNet layers =
**(11,12)**; 110K = **113,880 imgs / 569,709 pairs** (COCO2017 − 5,000 Karpathy-test).
See `experimental_setup_materials/remaining/README.md`.

**⚠ Still NEEDS-AUTHOR:**
1. **ReferItGame** exact redistribution source/release (pre-built JSONL; build script removed).
2. **§5 Pathology** — absent from this repo (UNI/PubMedBERT/CRC100K/SICAP/LC25000 code & data).

(Per-item detail: `experimental_setup_materials/README.md` + `.../remaining/README.md`.)
