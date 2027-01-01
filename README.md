# PAL — Projection-free Anchor Learning

<!-- TODO(paper): title / venue once available. -->

<!-- TODO(paper): badges — arXiv / OpenReview / project page.
[![Paper](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
-->

<!-- TODO(paper): author list. -->

---

## Overview

<!-- TODO(paper): overview paragraph + teaser figure. -->

PAL (Projection-free Anchor Learning) aligns pretrained unimodal foundation
models (vision + text) with **limited paired data** — tens of thousands of pairs
rather than the millions typically used — building on the STRUCTURE
regularization setting.

## Key Contributions

<!-- TODO(paper): fill in from the paper. -->

## Installation

### Docker (recommended)

A prebuilt environment image is on Docker Hub
([`shiwonkim/pal:v1`](https://hub.docker.com/r/shiwonkim/pal)) — Python 3.10 +
PyTorch 2.1.2+cu118 and all dependencies. Code and data are mounted at runtime.

```bash
git clone <this-repo> PAL && cd PAL
bash docker/launch.sh /path/to/PAL /path/to/data
```
See [`docker/README.md`](docker/README.md) for details.

### Local (conda / pip)

Python 3.10 with PyTorch 2.1.2+cu118 (install those first, or just use the Docker
image), then:
```bash
pip install -r docker/requirements.txt
```

## Data

Datasets live under `data/` (gitignored). See **[`docs/data_setup.md`](docs/data_setup.md)**
for the per-dataset layout — COCO / Flickr30k and the zero-shot classification sets for
the main benchmark, PathCap / CRC-100K / SICAP / LC25000 for the pathology application.

## Quick Start

The pipeline is two entry points, optionally chained by `run_pipeline.sh`:

```bash
# train: features (cache, or extract on a miss) -> alignment layers -> checkpoint
python -m src.train --config_path configs/pal/vitl_roberta/token_k512.yaml

# eval: load a checkpoint -> retrieval + zero-shot classification
python -m src.eval --config_path <config> --ckpt <checkpoint.pth> \
    --label <any> --zs cifar100,stl10 --rt flickr30,coco_karpathy

# zero-shot segmentation / phrase grounding (their own CLIs)
python -m src.evaluation.zero_shot_segmentation --config <config> --checkpoint <ckpt> --dataset voc2012 ...
python -m src.evaluation.grounding --config_path <config> --ckpt <ckpt> --method anchor_codebook ...

# or train+eval chained:
CKPT=<checkpoint.pth> bash run_pipeline.sh configs/pal/vitl_roberta/token_k512.yaml
```

Multi-seed runs: repeat training with `--seed 42`, `--seed 44`, `--seed 123`.
Data-scale sweeps: set `training.n_random_subsample_train`.

## Pathology (Table V / App. E)

The pathology application runs through the same two entry points — only the encoder pair
and the data change, via config. Its reproduction path spans several documents, so the
order is:

```bash
# 1. lay out the crc100k / sicap / lc25000 / pathcap trees   -> docs/data_setup.md

# 2. PathCap ships no split and no length filter, so build the selection CSVs first
python -m src.datasets.pathcap_selection

# 3. train one of the five methods at the pathology encoder pair (UNI + PubMedBERT)
python -m src.train --config_path configs/pal/uni_pubmedbert/token_k512_pathcap.yaml

# 4. eval on the paper's five pathology benchmarks
python -m src.eval --config_path configs/pal/uni_pubmedbert/token_k512_pathcap.yaml \
    --ckpt <checkpoint.pth> --label <any> \
    --zs crc100k,sicap,lc25000_lung,lc25000_colon,lc25000
```

- **Configs** — all five methods (ReLATE / STRUCTURE / SAIL / FreezeAlign / CSA) ship at
  `configs/<method>/uni_pubmedbert/*_pathcap.yaml`, each differing from its
  `vitl_roberta` sibling only in the encoders, data and layer pair. See
  [`configs/README.md`](configs/README.md).
- **Data layout and the selection build** (including `--verify`, which reproduces the
  tracked CSVs byte-for-byte) — [`docs/data_setup.md`](docs/data_setup.md).
- **Frozen-VLM reference rows** (CLIP / QuiltNet / PLIP / CONCH / MUSK) have their own
  runners and **their own conda envs** —
  [`scripts/vlm_baselines/README.md`](scripts/vlm_baselines/README.md). Do not install
  them into the pipeline env: `open_clip` pulls timm >= 1.0, which breaks the `torch.fx`
  feature extractor this pipeline depends on.
- Quadratic-weighted Cohen's kappa is computed for every benchmark but is only meaningful
  for SICAP, the one benchmark whose labels are ordinal.

## Results & logs — the output contract

Everything a run produces is written to a single self-describing directory under
`results/` (no wandb account required — wandb is an optional mirror):

```
results/<run_id>/                      # run_id = <config-stem>_seed<N>, e.g.
                                       #   pal-vitl_roberta-token_k512_seed44
├── config.yaml                        # the exact merged config used
├── checkpoints/checkpoint-epoch<N>.pth
├── train.log / eval.log / grounding.log
└── eval/
    ├── retrieval.csv  zero_shot.csv  grounding.csv   # (segmentation.csv)
    └── confusion/<dataset>.csv        # raw confusion matrices (per-class recoverable)
```

- `run_id` is derived from the config path + seed, so `src.train` and `src.eval`
  agree on the directory without any flag.
- Eval CSVs are **tidy-long**: one row per scalar measurement with columns
  `run_id, seed, task, dataset, direction, metric, value`. Aggregate across seeds
  (e.g. mean±std per method/dataset) downstream from these files.

## Configuration

YAML configs live in `configs/`, one directory per alignment method:

- `configs/pal/` — **PAL** (the method); `configs/default.yaml` — shared base
- `configs/{linear,mlp,fa,sail,csa,clip}/` — baseline / comparison methods
- `configs/dryrun/` — small smoke configs

## Project Structure

```
PAL/
├── configs/                 # YAML configs (one dir per method)
├── docker/                  # environment image (Dockerfile, requirements, launch.sh)
├── docs/                    # data_setup.md + refactor notes
├── src/
│   ├── train.py, eval.py    # entry points
│   ├── models/
│   │   ├── alignment/       # alignment layers (pal, linear, mlp, fa, sail, csa)
│   │   └── backbones/       # frozen feature extractors (LLM / vision loaders)
│   ├── training/            # trainers, loss, optim
│   ├── features/            # FeatureStore (extract-or-load) + FeatureSpec
│   ├── datasets/            # dataset loading + grounding_prep (build grounding JSONL)
│   ├── evaluation/          # retrieval, zero-shot, segmentation, grounding CLIs
│   └── utils/               # checkpoint, run_io (output contract), yaml_loader, ...
├── scripts/
│   ├── analysis/            # learned-anchor analysis (Fig 7/8); not the main eval
│   └── vlm_baselines/       # frozen-VLM references, natural + pathology (separate envs)
├── run_pipeline.sh          # train -> eval chain
└── data/, results/          # datasets / outputs (gitignored)
```

## Citation

<!-- TODO(paper): PAL citation once available. -->

This work builds on STRUCTURE:
```bibtex
@inproceedings{groger2025structure,
  title={With Limited Data for Multimodal Alignment, Let the {STRUCTURE} Guide You},
  author={Gr{\"o}ger, Fabian and Wen, Shuo and Le, Huyen and Brbic, Maria},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://openreview.net/forum?id=IkvQqD7hk3}
}
```
