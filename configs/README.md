# Configs

This directory ships **one runnable config per method at the default encoder pair**
(DINOv2 ViT-L/14 + RoBERTa-Large), which together reproduce the main comparison in
the paper (Tables I–II), plus the same five methods at the pathology encoder pair
(UNI + PubMedBERT on PathCap) for Table V. Every other experiment — the other encoder
pairs and the ablations — is reproduced by **editing one of these base configs** as
documented in the tables below. The alignment-layer implementations for
every method remain in `src/models/alignment/`, so the reproduction edits only change
config fields, never code.

## Quick start

```bash
# train one alignment layer pair (extract-or-load features → train → checkpoint)
CUDA_VISIBLE_DEVICES=0 python -m src.train --config_path configs/pal/vitl_roberta/token_k512.yaml

# evaluate a checkpoint (retrieval + zero-shot; segmentation/grounding have their own CLIs)
CUDA_VISIBLE_DEVICES=0 python -m src.eval  --config_path configs/pal/vitl_roberta/token_k512.yaml

# or chain both
CUDA_VISIBLE_DEVICES=0 bash run_pipeline.sh configs/pal/vitl_roberta/token_k512.yaml
```

Each config uses `!include ../../default.yaml` and overrides only what it needs.
`configs/default.yaml` is our shared base (not immutable).

Trainable methods report the mean over 3 seeds — reproduce by repeating training
with `--seed 42`, `--seed 44`, `--seed 123` (overrides `random_state`; checkpoints
are written to per-seed directories, so runs never overwrite each other).

## Runnable configs (main comparison — Tables I, II)

| config | method | role |
|---|---|---|
| `pal/vitl_roberta/token_k512.yaml`          | **ReLATE** (ours) | main method (K=512, ASP, τp=0.03) |
| `mlp/vitl_roberta/mlp_d512_struct.yaml`     | STRUCTURE [14]    | MLP variant (rank-64 residual + gate) |
| `sail/vitl_roberta/sail_star_concat.yaml`   | SAIL [13]         | gated StarMLP, CLS⊕mean-patch |
| `fa/vitl_roberta/fa_d512.yaml`              | FreezeAlign [12]  | projection module on global+patch |
| `csa/vitl_roberta/csa_d512.yaml`           | CSA [10]          | training-free (CCA), 512 dims |
| `asif/vitl_roberta/fixed_asp_trick.yaml` | ASIF fixed anchors [9] | ablation baseline (Table III / App B.1) |
| `attn_pool/vitl_roberta/attn_pool_d512_token.yaml` | Learned-query MHA | ablation baseline (Table III) |
| `pal/uni_pubmedbert/token_k512_pathcap.yaml` | **ReLATE** (ours) | pathology application (Table V / App E) |
| `mlp/uni_pubmedbert/mlp_d512_struct_pathcap.yaml` | STRUCTURE [14] | pathology baseline (Table V) |
| `sail/uni_pubmedbert/sail_star_concat_pathcap.yaml` | SAIL [13] | pathology baseline (Table V) |
| `fa/uni_pubmedbert/fa_d512_pathcap.yaml` | FreezeAlign [12] | pathology baseline (Table V) |
| `csa/uni_pubmedbert/csa_d512_pathcap.yaml` | CSA [10] | pathology baseline (Table V) |

## Shared skeleton

All general-domain configs above share (via `default.yaml` + identical overrides):
image/text layers `(23, 24)`, batch size `4096`, AdamW with cosine annealing,
`CLIPLoss` at contrastive temperature `τ = 0.05`, and the COCO 2014 alignment set
(82,783 pairs). They differ **only** in the alignment layer and a few method toggles.

They also share the evaluation axes, which the paper requires ("all methods share
frozen encoders, layer pairs, alignment data, and evaluation splits"):

| axis | value | set by |
|---|---|---|
| zero-shot classification | `stl10, cifar100, caltech101, dtd, eurosat` | `evaluation.zero_shot_datasets` (identical in all seven configs) |
| cross-modal retrieval | `flickr30, coco_karpathy` (R@1) | `evaluation.retrieval_datasets` (identical in all seven) |
| zero-shot segmentation | `voc2012, pascal_context, ade20k` | `--dataset` on `src.evaluation.zero_shot_segmentation`, not the config |
| phrase grounding | `flickr30k, referit, refcoco` (RefCOCOg) | `--dataset` on `src.evaluation.grounding`, not the config |

`src/eval.py` overrides the zero-shot list from `--zs` when given, so a per-run subset
is a CLI argument -- do not edit it into a config, or the methods stop being comparable.

### Method axis (Tables I, II)

To run a different method at the default encoder, change `training.alignment_layer_name`
(+ its kwargs) and the listed extras. Everything else stays as in the base config.

| method | `alignment_layer_name` | `alignment_layer_kwargs` | extra overrides |
|---|---|---|---|
| ReLATE      | `PALAlignmentLayer`    | `num_anchors: 512, pool_temperature: 0.03, projector_dim: 0` | `training.token_level: true`, `evaluation.token_level_zero_shot: true` |
| STRUCTURE   | `ResLowRankHead`       | `dim_alignment: 512, rank: 64, dropout_p: 0.1, gate_init: 0.0` | `features.pool_img: cls`, `features.pool_txt: avg`, `training.clip_loss.structure_lambda: 10.0` |
| SAIL        | `SAILAlignmentLayer`   | `dim_alignment: 512, width_factor: 8, concat_cls_patch: true` | `training.token_level: true`, `evaluation.token_level_zero_shot: true` |
| FreezeAlign | `FAAlignmentLayer`     | `embed_dim: 512, dropout: 0.1` | `training.token_level: true`, `evaluation.token_level_zero_shot: true` |
| CSA         | — (training-free)      | — | `training.cca: true` (CCA, 512 canonical dims; no gradient training) |

## Encoder axis (Fig. 6 / App. D, Tables A5–A8)

Single-seed (seed 42) runs across six frozen encoder pairs. To reproduce any pair,
start from the method's base config and set the encoder fields below. `pool_txt`
applies to baselines that need a sample-level text feature (ReLATE uses ASP on tokens).

| encoder tag | `alignment.lvm_model_name` | `alignment.llm_model_name` | `layer_img` | `layer_txt` | text pooling |
|---|---|---|---|---|---|
| `vitl_roberta` *(default)* | `vit_large_patch14_dinov2.lvd142m` | `sentence-transformers/all-roberta-large-v1` | 23 | 24 | mean |
| `vitl_mpnet`     | `vit_large_patch14_dinov2.lvd142m` | `sentence-transformers/all-mpnet-base-v2` | 23 | 12 | mean |
| `vitl_qwen25`    | `vit_large_patch14_dinov2.lvd142m` | `Qwen/Qwen2.5-0.5B` | 23 | 23 | last-token (`pool_txt: last`) |
| `vitl_gteqwen2`  | `vit_large_patch14_dinov2.lvd142m` | `Alibaba-NLP/gte-Qwen2-1.5B-instruct` | 23 | 28 | last-token (`pool_txt: last`) |
| `vitb_roberta`   | `vit_base_patch14_dinov2.lvd142m`  | `sentence-transformers/all-roberta-large-v1` | 11 | 24 | mean |
| `vitb_mpnet`     | `vit_base_patch14_dinov2.lvd142m`  | `sentence-transformers/all-mpnet-base-v2` | 11 | 12 | mean |

## ReLATE ablations (edit `pal/vitl_roberta/token_k512.yaml`)

All ReLATE ablations use the default ViT-L/RoBERTa-L pair; brackets mark the default.

| study | field | values | paper |
|---|---|---|---|
| Number of anchors K       | `alignment_layer_kwargs.num_anchors`     | 32, 64, 128, 256, **[512]** | Fig. 4 |
| Pooling temperature τp     | `alignment_layer_kwargs.pool_temperature` | 0.02, **[0.03]**, 0.05, 0.07, 0.10 | Table IV |
| Pooling method             | `alignment_layer_kwargs.pool_method`      | **[cap = ASP]**, `mean`, `max` | Table III |
| Additional projection head | `alignment_layer_kwargs.projector_dim`    | **[0]**, 512 | App. B.2 |
| 110K alignment set         | `features.dataset`                        | **[coco]** → `coco2017` (113,880 pairs) | App. C / Table A4 |
| Data scale (1K–50K)        | `training.n_random_subsample_train`       | 1000, 2000, 5000, 10000, 20000, 50000 (**[full]** = unset) | Fig. 5 / App. C.2 |

`token_level` is read from **`training.token_level`** (`src/features/feature_spec.py:85`,
`src/training/trainers/alignment_trainer.py:121`); `features.token_level` is read by
nothing, so setting it there silently trains the CLS path instead.

## Anchor-formulation ablation (Table III / App. B.1, Table A2)

Fixed (ASIF-based) anchors reuse `PALAlignmentLayer` with `fix_anchors: true`: the
anchors are frozen pooled embeddings of paired image–caption samples. Start from
`asif/vitl_roberta/fixed_asp_trick.yaml` and vary:

| axis | field(s) | values |
|---|---|---|
| Pooling | `alignment_layer_kwargs.pool_method` | `mean`, `max`, `cap` (= ASP) |
| ASIF similarity processing ("trick") | `alignment_layer_kwargs.topk` + `sim_exponent` | **on:** `topk: 512` (K=512) or `800` (K=82K), `sim_exponent: 8.0`; **off:** omit both |
| Anchor budget K | `alignment_layer_kwargs.num_anchors` | `512` (K=512) or `82783` (K=82K) |

The learned-query MHA baseline (Table III, top row) is a distinct layer:
`attn_pool/vitl_roberta/attn_pool_d512_token.yaml` (`AttnPoolAlignmentLayer`,
`num_heads: 8`, `mlp_ratio: 4`).

## Pathology (Table V / App. E)

`pal/uni_pubmedbert/token_k512_pathcap.yaml` aligns frozen **UNI** (`hf-hub:MahmoodLab/UNI`,
block 23) and **PubMedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`,
layer 12) on **PathCap** (220,318 train / 1,500 val pairs), with `pool_temperature: 0.05`
and `τ = 0.05`. The four pathology baselines (CSA / STRUCTURE / SAIL / FreezeAlign) ship
as sibling configs under `<method>/uni_pubmedbert/`: each is its `vitl_roberta`
counterpart with the encoders, dataset/selection and layer pair swapped and nothing
else, so the five differ only in the alignment layer.

All five declare the paper's five benchmarks in `evaluation.zero_shot_datasets`
(CRC-100K, SICAP, LC25000-lung/-colon, LC25000 5-way), but `src/eval.py` takes the
list from `--zs` (`ZS=` for `run_pipeline.sh`), so narrow it there per run. Build the
PathCap selection first with `python -m src.datasets.pathcap_selection`; the eval
trees are laid out in `docs/data_setup.md`. Quadratic-weighted kappa
(`top1_kappa_quadratic`, Table A9) is computed for every benchmark but is only
meaningful for SICAP, whose labels are ordinal.

## Other directories

- `default.yaml` — shared defaults (our modified base; not immutable).
- `_reference_structure/` — original STRUCTURE configs, kept untouched for reference only; do not run.
- `dryrun/` — smoke-test configs.
- `clip/` — CLIP zero-shot/eval reference config.
