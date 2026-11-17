# Experimental Setup materials — batch 1 (priority)

Covers the priority items in `experimental_setup_materials_ko.md` §7: layer
selection, validation/checkpoint criteria, actual LR, prompt metadata, retrieval
split/helper, grounding annotation sources, baseline & ablation configs. Facts are
**verified from code**; items needing the author (not in code) are flagged
**⚠NEEDS-AUTHOR**. Pathology (§5) and non-ablation analysis (§6: data-scaling,
encoder-diversity details, cost) are the **next batch**.

Each file is copied with a role folder; the original repo path is given below.
"main run" = PAL token-level K=512 (`configs/pal/vitl_roberta/token_k512.yaml`),
seeds 42/44/123.

---

## §2 Common training & layer selection → `common_training/`

### Layer selection — it is **mutual-kNN, NOT CKA**
`measure_alignment.py` (`compute_score`) + `metrics.py` (`mutual_knn`); caller
`alignment_trainer.py:compute_layer_alignment`. **⚠ The draft's "CKA" is wrong —
correct to mutual-kNN.**
- metric: mutual-kNN = mean over samples of the top-k nearest-neighbour **set
  overlap** between the two modalities' aligned features.
- data: **5,000** random train samples (`layer_selection.n_samples`).
- k: `topk="rice"` ⇒ `ceil(2·N^{1/3})` ≈ **34** at N=5000.
- grid: image blocks 0–23 × text layers 0–24 (≈600 pairs).
- rule: `best_only=true` → the single highest-scoring pair. For ViT-L/RoBERTa this
  is **(23, 24)**, mutual-kNN score ≈ 0.29 (see `layer_selection_scores.csv`, the
  per-pair scores). The main configs then **pin** (23,24) to skip re-running it.

### LR-finder + actual LR
`base_trainer.py:find_optimal_learning_rate`. Sweeps LR 1e-7→10 (log, ~100 iters),
smooths the loss (EMA), takes the steepest-descent point ÷5. The chosen LR is
stored in each run's checkpoint `config`. **Actual main-run values** (read from
checkpoints): **seed42 = 2.0e-4, seed44 = 2.0e-4, seed123 = 2.4e-4** (per-seed).

### Train / val split + checkpoint criterion
`data_utils.py:get_datasets` ("coco" branch). Official COCO2014 splits — **train =
train2014 (82,783 images), val = val2014 (~40,504 images)**; `drop_duplicates=true`
+ `n_dup_samples=1` ⇒ **one caption per image** both splits. Checkpoint = **minimum
validation CLIP loss** (symmetric InfoNCE), early-stopping **patience 200**, max
`n_epochs=1000`, best weights restored. **best_epoch**: seed42 173, seed44 178,
seed123 111 (file name = best+patience, e.g. epoch373/378/311).

⚠NEEDS-AUTHOR: GPU model/VRAM, wall-clock time (not logged).

---

## §3 Task evaluation → `evaluation/`

### Classification (`zero_shot_metadata.py`)
Datasets STL10/CIFAR100/Caltech101/DTD/EuroSAT. **Ensemble** templates per dataset
(STL10 2, CIFAR100 18, Caltech101 34, DTD 8, EuroSAT 3). Reported key =
**`top1_acc_micro`** (both micro & macro computed; micro in the final CSVs).

### Retrieval (`retrieval.py`)
- **Flickr30k test**: 1,000 images / 5,000 captions (split file `flickr30k/test.txt`).
- **COCO Karpathy test = 5K protocol**: 5,000 images / 25,010 captions (split
  `data/COCO/karpathy_splits/dataset_coco.json`, Stanford Karpathy). NOT 1K/5-fold.
- gallery deduped to unique images (`evaluation.drop_duplicates`); multiple positive
  captions grouped by image for I2T; report **R@1 both directions** (I2T, T2I).

### Segmentation (`../zero_shot_segmentation.py`, already in `protocol/`)
VOC2012 21 (bg idx0, ignore 255), PASCAL-Context 60 (bg idx0, ignore 255), ADE20K
151 (idx0 = unknown → ignore). **mIoU-fg excludes background** (rows[1:]); 80 OpenAI
ImageNet templates (ensemble).

### Grounding (`../grounding.py`, `../grounding_refcoco.py`, already in `protocol/`)
- Flickr30k Entities: phrase↔box from XML; test split `flickr30k/test.txt`; **multiple
  GT boxes per phrase** (hit = argmax pixel in ANY box).
- ReferItGame / RefCOCOg: JSONL (`data/referit/*.jsonl`, `data/refcoco/*.jsonl`),
  **test** split, one box per expression. Same pointing-hit rule.
- ⚠NEEDS-AUTHOR: **RefCOCOg variant (UMD vs Google)** — not encoded in the eval code;
  state which annotation source was used.

### Aggregation (`common_training/extract_b6_perdataset.py`)
Per-dataset value within a seed → mean/std across seeds {42,44,123}; single-seed →
std blank. ⚠NEEDS-AUTHOR / confirm: this helper uses **population** stdev
(`pstdev`), but the final published tables were audited as **sample** std — confirm
which the paper reports (the `csv_final` tables use sample std per our audit).
Same-seed checkpoints are reused across tasks by `_seed<N>` dir convention (not
enforced in code).

---

## §4 Baselines & ablations → `baselines/`, `ablation/`

### Baselines (main = the `_struct` variants, per `checkpoint_provenance.csv` + runners)
All share encoders, pinned (23,24), batch 4096, and eval splits with PAL; differ only
in the alignment head. Configs in `baselines/configs/`, classes in `baselines/src/`:

| baseline | config | class | head |
|---|---|---|---|
| Linear | `linear_d512_struct.yaml` | `LinearAlignmentLayer` | Linear 1024→512 |
| STRUCTURE | `mlp_d512_struct.yaml` | `ResLowRankHead` | residual low-rank + learnable gate (rank 64) |
| FA (FreezeAlign) | `fa_d512.yaml` | `FAAlignmentLayer` | per-modality PatchProjection + proj head (token-level) |
| SAIL | `sail_star_concat.yaml` | `SAILAlignmentLayer` | StarMLP gated unit (width×8), concat CLS+mean |
| CSA | `csa_d512.yaml` | `NormalizedCCA` | **training-free** closed-form CCA (SVD) |
| PAL | `../token_k512.yaml` | `PALAlignmentLayer` | K=512 anchors, CAP |

- **CSA** is training-free (analytic CCA fit on pooled train features); it needs the
  bespoke `baselines/csa_clsret.py` / `csa_seggr.py` (src.train/src.eval don't apply).
- **Dense decode per baseline** (`../zero_shot_segmentation.py`): pal→`anchor_codebook`
  (K-dim anchor profile), fa→`fa`, {linear,mlp,sail}→`linear_perpatch`, direct→
  `direct_cosine`. ⚠ Describing ALL as a blanket "MaskCLIP trick" is **inaccurate**:
  only `direct_cosine` is raw-encoder MaskCLIP; the others apply the trained alignment
  head per patch then cosine. State this precisely.

### Ablations (`ablation/configs/`) — one axis changed vs `token_k512`
- **ASIF fixed-anchor**: `fixed_pooled.yaml` (K=512, `fix_anchors=true`, no trick),
  `fixed_pooled_k82783.yaml` (K=82783, `topk=800`, `sim_exponent=8.0`, batch 64).
  Anchors set from data pairs (`set_anchors_from_data`, frozen). `_postprocess` order:
  topk → `clamp(≥0).pow(sim_exponent)` → L2-norm.
- **ASIF pooling×trick** (`asif_table3/fixed_{asp,max,mean}_trick.yaml`): pool
  method × {topk=512, sim_exponent=8.0}.
- **MHA / learned-query** (`attn_pool_d512_token.yaml`, `AttnPoolAlignmentLayer`): 1
  learnable query, `num_heads=8`, dim 512, mlp_ratio 4 (manual SDPA).
- **Projector** (`token_k512_proj512.yaml`): PAL + BottleneckProjector(dim 512),
  `grad_checkpoint=true`.
- **K-sweep** (`token_k{32,64,128,256,512,1024}.yaml`): K=1024 needs `grad_checkpoint`.
- **Pooling** (`token_k512_{max,meanpool}.yaml`) / **τ-sweep**
  (`token_k512_tau0.{02,05,07,1}.yaml`).
- ⚠NEEDS-AUTHOR: K-sweep / τ-sweep / encoder-diversity are **single-seed (42)** per
  our records — confirm for the paper. (`token_k512_coco2017.yaml` is a COCO2017
  variant — not the main train2014 run; ignore unless specifically used.)

---

---

## §6 Additional analysis (batch 2) → `analysis/`

(§5 Pathology is **not in this repo** — UNI/PubMedBERT/CRC100K/SICAP/LC25000 code &
data are absent here; nothing to deliver for it.)

### Data scaling → `analysis/data_scaling/`
Driver `run_scarce_multiseed.sh` (+ `rerun_sweep.sh`), subset entry `train_subset.py`;
subsample logic in `../../alignment_trainer.py` (prepare_features, `n_random_subsample_train`).
- **Sizes**: 500, 1000, 2000, 5000, 10000, 20000, 50000 **image–caption pairs**, plus
  **full (82,783)** and **110K**.
- **Sampling**: `torch.randperm(N)[:size]` seeded by `random_state` → **independent
  per-size subset (NOT nested)**; captions chosen implicitly by the sampled rows
  (post-dedup = 1 caption/image). **Val set & schedule held fixed** across sizes
  (n_epochs 1000, patience 200).
- **Seeds**: 500–50000 are **3-seed (42/44/123)**; full & 110K are **single-seed (42)**.
- **110K source** (the reviewer's question): **full COCO2017 train** (569,709 pairs)
  with Karpathy-test IDs filtered out → ~110–118K; `csa_d512_coco2017.yaml` +
  `data_utils.py` COCO2017 loader. (Main run uses COCO2014/Karpathy-train = 82,783.)
- CSVs: `figure5_datascale.csv` + `from_figure5_datascale_per_dataset.csv`.

### K / pooling-temperature sweeps → `analysis/sweeps/` (configs in `../ablation/configs/`)
- **K** ∈ {32, 64, 128, 256, 512, 1024} (`token_k{...}.yaml`), **τ** ∈ {0.02, 0.03,
  0.05, 0.07, 0.1} (`token_k512_tau*.yaml`; 0.03 = main). Driver `run_ksweep_multiseed.sh`.
- Both sweeps **multi-seed (42/44/123)**; everything else held at the main run
  (pin (23,24), batch 4096, contrastive 0.05, K=512 for τ-sweep / τ=0.03 for K-sweep).
- CSVs: `figure4_ksweep.csv`, `table4_tau_ablation.csv` (+ per-dataset appendix).

### Encoder diversity → `analysis/encoder_diversity/` (**single-seed 42**)
6 combos in `figure6_encoder_diversity.csv`, each with all 5 methods (PAL+4 baselines):

| combo | vision (`lvm`) | text (`llm`) | layer img/txt | pool_txt |
|---|---|---|---|---|
| vitl_roberta | `vit_large_patch14_dinov2.lvd142m` | `sentence-transformers/all-roberta-large-v1` | 23/24 | avg |
| vitl_qwen25 | ″ | `Qwen/Qwen2.5-0.5B` | 23/23 | **last** |
| vitl_gteqwen2 | ″ | `Alibaba-NLP/gte-Qwen2-1.5B-instruct` | 23/28 | **last** |
| vitl_mpnet | ″ | `sentence-transformers/all-mpnet-base-v2` | 23/12 | avg |
| vitb_roberta | `vit_base_patch14_dinov2.lvd142m` | roberta-large | 11/24 | avg |
| vitb_mpnet | `vit_base_patch14_dinov2.lvd142m` | all-mpnet-base-v2 | (runtime-selected) | avg |

- Input 224×224, token_level, K=512, τ=0.03, batch 4096 — all layers **pinned** (from
  earlier mutual-kNN selection) except vitb_mpnet (selected at runtime). Decoder LLMs
  (qwen25, gteqwen2) use `pool_txt="last"`. identifiers cross-checked vs
  `checkpoint_provenance.csv`.
- ⚠NEEDS-AUTHOR: `maevitl_roberta` (MAE ViT-L/16, layer 19/24) config exists but is
  **NOT in figure6** — confirm whether it's intentionally excluded or pending.

### Computational cost → `analysis/cost/bench_cost.py`
Marginal cost of the **alignment layer only** (frozen backbone, synthetic inputs):
params / FLOPs / fwd latency / fwd+bwd latency / peak activation mem, per method
(linear/mlp/fa/sail/pal). Defaults B=64, D=1024, T_img=257, T_txt=64; warmup 20,
reps 100, `torch.cuda.synchronize()`, per-sample = batch-time/B. Param count =
alignment layer only (encoders excluded). **Excludes** feature extraction. ⚠NEEDS-AUTHOR:
GPU model (not logged).

### Qualitative figures → `analysis/qualitative/`
`render_grounding_panels.py` (4-col panels: image+GT | PAL | SAIL | FA heatmaps +
contact sheet) + `mine_grounding_candidates.py` (hard-positive mining: PAL hit inside
GT box, baseline outside). Heatmap = per-patch cosine → bilinear upsample to (H,W) →
argmax pixel marked (green in-box / red out). The pipeline `src/visualization/` is
**absent** (removed); these standalone scripts are the figure source. ⚠NEEDS-AUTHOR:
the exact sample-selection file (`fig10_sailfa.json`) criteria are not in the script.

### Anchor overlap
Already delivered: `../../anchor_overlap_methods.md` + `../../anchor_overlap_pal_k512_3seed.csv`
(hard/soft Dice, 3-seed, k∈{1,5,10,20,50}). No additional details needed.

---

## Software versions → `common_training/software_versions.txt`
Python 3.10.13, PyTorch 2.1.2 (CUDA 11.8 / cuDNN 8700), torchvision 0.16.2,
timm 0.9.16, transformers 4.45.2, numpy 1.26.4, scikit-learn 1.5.2, pandas 2.3.3.

## Outstanding — mostly RESOLVED (detail in `remaining/README.md`)
Closed by author confirmation (`supplementary_setup_remaining_materials_ko.md` §3) +
remaining code lookups:
- ✅ GPU = **NVIDIA Quadro RTX 8000**; cost wall-clock/VRAM/latency **dropped**.
- ✅ std = **sample** (population `pstdev` helper not used).
- ✅ **maevitl_roberta excluded** (intentional); "CKA" → **mutual-kNN** (writing fix);
  FreezeAlign dim 512.
- ✅ RefCOCOg = **UMD**; ViT-B/MPNet layers = **(11,12)**; 110K = **113,880 imgs /
  569,709 pairs** (COCO2017 − 5,000 Karpathy-test); Fixed-82K token ASIF = topk 800 /
  sim_exp 8.0 / 82,783 frozen anchors; data-scaling subsets = nested prefixes per seed.

**⚠ Still NEEDS-AUTHOR:** ReferItGame exact redistribution source/release (pre-built
JSONL; build script removed).

Everything else requested in `method_additional_materials_ko.md` (§1–6) and
`experimental_setup_materials_ko.md` (§1–4, §6, and the non-pathology remaining items)
is organized here with source + config + CSV + notes. §5 **Pathology** is absent from
this repo (nothing to deliver).
