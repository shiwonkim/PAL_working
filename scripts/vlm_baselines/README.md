# Frozen-VLM baselines & CLIP reference

Standalone scripts that score off-the-shelf vision-language models with the same
protocols PAL is evaluated with, so they can sit next to PAL in the paper's tables.
They are **not** part of the `src` pipeline and **do not run in the `structure` env**.

## Environments — read this first

| env | torch | timm | open_clip | runs |
|---|---|---|---|---|
| `structure` | 2.1.2 | **0.9.16** | — | the PAL pipeline (`src/`). *Not used here.* |
| **`vlm_eval`** | 2.1.2 | 1.0.28 | 3.3.0 | every script below except `musk_zs.py` |
| **`musk`** | 2.0.1 | 0.9.8 | 2.32.0 | `musk_zs.py` only |

**Why separate envs:** `open_clip` pulls in timm ≥ 1.0, and the PAL pipeline's
`torch.fx` feature extractor only works with timm 0.9.16 — installing open_clip into
`structure` breaks PAL training/eval. MUSK in turn pins torch 2.0.1 / timm 0.9.8, which
neither of the other two can satisfy.

```bash
# vlm_eval  (CLIP / CONCH / QuiltNet / PLIP)
conda env create -f scripts/vlm_baselines/environment_vlm_eval.yml
conda activate vlm_eval

# musk
bash scripts/vlm_baselines/musk_env_setup.sh      # clones lilab-stanford/MUSK, builds `musk`
conda activate musk
```

CONCH (`MahmoodLab/CONCH`) and MUSK (`xiangjx/musk`) weights are gated on Hugging Face —
`huggingface-cli login` before running. `vlm_pathology_zs.py` and `musk_zs.py` resolve datasets under the repo's `data/` symlink
and honour `PAL_DATA_ROOT`; the older scripts hardcode `~/STRUCTURE/data/...` in the
constants at the top of each file.

## Pathology zero-shot classification

The paper's pathology table. Every model is scored with the same protocol: CONCH's 22
histopathology templates × {the single class name | per-class synonyms}, prototype =
renormalised mean of the unit prompt embeddings, cosine argmax. Class names, synonym
groups and templates all come from `src/evaluation/zero_shot_metadata.py`, which is also
what `src/eval.py` feeds the trained alignment layers (`evaluation.use_synonyms:
{true,false}`) — so the frozen-VLM rows and the PAL rows are directly comparable.

| benchmark | eval set | classes |
|---|---|---|
| `crc100k` (NCT-CRC-HE-7K) | 7,180 | 9 |
| `sicap` (SICAPv2 test) | 2,122 | 4 — **ordinal** (benign, G3, G4, G5) |
| `lc25000_lung` | 15,000 | 3 |
| `lc25000_colon` | 10,000 | 2 |
| `lc25000` (combined 5-way) | 25,000 | 5 |

`vlm_pathology_zs.py` and `musk_zs.py` print four metrics per cell: plain accuracy,
balanced accuracy, weighted F1, and quadratic-weighted Cohen's κ (the older scripts print
accuracy and balanced accuracy only). bacc + weighted F1 are the pair CONCH reports (PLIP
reports weighted F1 alone). **κ is only meaningful on `sicap`**, the one benchmark whose
label index order is the grade order; it is printed on the nominal benchmarks too but
must not be reported there.

`RESULTS_crc_zeroshot.md` predates the other four benchmarks and the two fixes below, so
it covers CRC100K only; re-run the commands here for the current numbers.

| script | env | models | note |
|---|---|---|---|
| `vlm_pathology_zs.py` | vlm_eval | CLIP (ViT-B/16), QuiltNet, PLIP, CONCH | **preferred** — all five benchmarks × both prompt settings |
| `musk_zs.py` | musk | MUSK | same `--datasets` / `--modes`; separate env (MUSK pins torch 2.0.1 / timm 0.9.8) |
| `vlm_official.py` | vlm_eval | CLIP (ViT-B/16), QuiltNet, PLIP, CONCH | earlier run: CRC100K + SICAP, synonym prompts only, accuracy only; superseded by `vlm_pathology_zs.py` |
| `conch_zeroshot.py`, `quiltnet_plip_zs.py`, `clip_zs.py` | vlm_eval | one model each | earliest runs, with a simple 5-template ensemble; kept for provenance |

```bash
conda activate vlm_eval
CUDA_VISIBLE_DEVICES=1 python scripts/vlm_baselines/vlm_pathology_zs.py \
    --datasets crc100k sicap lc25000_lung lc25000_colon lc25000

conda activate musk
CUDA_VISIBLE_DEVICES=1 python scripts/vlm_baselines/musk_zs.py \
    --datasets crc100k sicap lc25000_lung lc25000_colon lc25000
```

Both default to `--modes syn nosyn` and every model. Images are encoded **once per
dataset** and shared across prompt settings, since a setting only changes the classifier
columns. Dataset roots default to the repo's `data/` symlink; override with
`PAL_DATA_ROOT=/abs/path`.

### Two settings that silently change the numbers

**CONCH input resolution.** `conch_ViT-B-16.json` declares `image_size: 448` and
`create_model_from_pretrained` builds the eval transform from it, so *not* passing
`force_image_size` upsamples every tile to 448. But CONCH's own CRC100K reproduction
notebook sets 224, so there is no single native value. Both were measured on every
benchmark and the better one is reported per benchmark, which favours the baseline
(balanced accuracy, 448 → 224):

| benchmark | nosyn | syn | reported |
|---|---|---|---|
| `crc100k` | 0.606 → 0.697 | 0.756 → **0.791** | 224 |
| `sicap` | 0.307 → 0.350 | 0.495 → **0.515** | 224 |
| `lc25000_lung` | 0.948 → 0.877 | **0.969** → 0.921 | 448 |
| `lc25000_colon` | 0.996 → 0.973 | **0.990** → 0.987 | 448 |
| `lc25000` (5-way) | 0.929 → 0.886 | **0.948** → 0.919 | 448 |

224/syn on `crc100k` reproduces CONCH's published 0.791 exactly, but the direction
**reverses** on LC25000 — so this is an empirical per-benchmark choice, not a rule, and
should be disclosed as one. (The three LC25000 cells are the same 768px images
relabelled, so they are one evidence point, not three. Effective magnification does not
explain it either: SICAP's 512px tiles would sit closer to native scale at 448, yet 224
wins there.) `vlm_pathology_zs.py` encodes this as `CONCH_RES` and defaults to
`--conch-image-size auto`, which looks each benchmark up and builds CONCH once per
distinct resolution; pass `224` or `448` to force one and reproduce the A/B above.
Asymmetry worth disclosing: CONCH gets two resolutions, the trained alignment layers get
one (224, fixed by the UNI r224 feature cache).

**CLIP QuickGELU.** Use `ViT-B-16-quickgelu`, not `ViT-B-16`. The OpenAI weights were
trained with QuickGELU, and since open_clip 2.24 the plain `ViT-B-16` config sets
`quick_gelu=False`, so pairing it with `pretrained="openai"` silently runs `nn.GELU`
where QuickGELU was trained — open_clip warns about it, and that warning is in the older
logs here. Measured A/B (`ViT-B-16` → `-quickgelu`): `crc100k` syn bacc 0.214 → 0.271,
weighted F1 0.191 → 0.247; `sicap` nosyn weighted F1 0.037 → 0.192 and plain accuracy
0.098 → 0.221. Balanced accuracy alone is mixed because the mismatched model collapses
onto a minority class, which inflates macro-recall while predicting almost nothing
correctly. `vlm_official.py` and the three per-model scripts still use the plain config
(they predate the fix); `vlm_pathology_zs.py` uses the correct pairing.

`prompts/` holds the prompt files `vlm_official.py` reads, kept for provenance:

- `conch_crc100k_prompts.json` — CONCH's official CRC100K prompts (9 classes × synonyms,
  22 templates).
- `sicap_prompts.json` — the CONCH-style Gleason synonyms (4 classes × 5); CONCH ships no
  official SICAP file.

Both are mirrored in `src/evaluation/zero_shot_metadata.py` (`DATASETS_TO_SYNONYMS`,
`DATASETS_TO_TEMPLATES`) — verified identical group-for-group — and that module, not
these files, is what `vlm_pathology_zs.py`, `musk_zs.py` and `src/eval.py` read.

`conch_zeroshot.py`, `quiltnet_plip_zs.py` and `clip_zs.py` also carry PCam hooks from the
same eval session; PCam is not part of this repo's benchmark (`src` registers it, but no
paper table uses it).

## Natural-image CLIP reference (`RESULTS_natural_UNIFIED.md`)

CLIP **ViT-L/14** evaluated under our own pipeline's protocols so it can be quoted as an
upper bound next to PAL (ViT-L). All in `vlm_eval`.

| script | task | results |
|---|---|---|
| `vlm_natural_zs.py` | zero-shot: STL10, CIFAR100, Caltech101, DTD, EuroSAT | `RESULTS_natural_UNIFIED.md` |
| `vlm_natural_retrieval.py` | retrieval: Flickr30k, COCO (CLIP-B/L, BLIP) | `RESULTS_natural_retrieval.md` |
| `maskclip_seg.py` | segmentation: VOC / Pascal Context / ADE20K via the MaskCLIP value-projection trick on our seg protocol | `RESULTS_natural_seg.md` |

Note the two tables use different CLIP checkpoints: **ViT-L/14** for the natural-image
reference (scale-matched to PAL's ViT-L backbone), **ViT-B/16** for the pathology table
(`vlm_official.py`, where CLIP is the generic-VLM baseline).
