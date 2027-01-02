# Dataset setup (`data/` layout)

How to populate `data/` so train / eval work. `data/` is gitignored (symlinked to
the real data in this working copy); a fresh checkout must place datasets under
`data/` in the layouts below. All paths are relative to `paths.data_path`
(default `./data`, set in `configs/default.yaml`).

Two categories:
- **Auto-download** (torchvision `download=True`) — created under `data/` on first
  run if absent. No manual step.
- **Manual** — you must download + unzip into the exact path. Code raises
  FileNotFoundError otherwise (or, for `download=False` torchvision sets, errors).

The dataset dispatch lives in `src/datasets/data_utils.py` (`get_datasets`) plus
`src/datasets/{coco,flickr30k}_dataset.py`. This doc mirrors that code — if they
diverge, the code wins.

---

## Paper benchmark datasets (train + zero-shot + retrieval)

### Training data (image–caption)

| Dataset | config name | Type | `data/` layout |
|---|---|---|---|
| **COCO** (train2014) | `coco` | manual | `data/COCO/annotations/captions_train2014.json`, `captions_val2014.json`; images in `data/COCO/train2014/`, `data/COCO/val2014/` |
| **Flickr30k** | `flickr30` | manual | `data/flickr30k/results.csv` (caption meta, `|`-delimited); split lists `train.txt` / `val.txt` / `test.txt`; images in `data/flickr30k/images/*.jpg` |

### Retrieval eval

| Dataset | config name | Type | `data/` layout |
|---|---|---|---|
| **COCO (Karpathy test)** | `coco_karpathy` | manual | Same as `coco` **plus** `data/COCO/karpathy_test_ids.json` (filters val2014 to the Karpathy test split; if the file is missing it silently falls back to full val2014) |
| **Flickr30k** | `flickr30` | manual | Same as training Flickr30k above (uses `test.txt`) |

### Zero-shot classification eval

| Dataset | config name | Type | `data/` layout / source |
|---|---|---|---|
| **CIFAR-100** | `cifar100` | auto | torchvision downloads to `data/cifar-100-python/` |
| **DTD** | `dtd` | auto | torchvision downloads to `data/dtd/` |
| **STL-10** | `stl10` | auto | torchvision downloads to `data/stl10_binary/` |
| **Caltech-101** | `caltech101` | **manual** | Download https://data.caltech.edu/records/mzrjq-6wc02 → unzip to `data/caltech-101/101_ObjectCategories/` (ImageFolder: one subdir per class) |
| **EuroSAT** | `eurosat` | **manual** | `wget https://madm.dfki.de/files/sentinel/EuroSAT.zip` → unzip to `data/eurosat/` (torchvision `EuroSAT(download=False)` reads `data/eurosat/2750/<class>/`) |

---

## Pathology benchmark datasets (PathCap training + zero-shot)

The pathology track (`configs/pal/uni_pubmedbert/token_k512_pathcap.yaml`) trains on
PathCap and evaluates zero-shot on five benchmarks. All five are **ImageFolder trees**
whose subfolder names are chosen so torchvision's alphabetical class ordering matches
`DATASETS_TO_CLASSES[<name>]` in `src/evaluation/zero_shot_metadata.py` — rename a
folder and the labels silently permute, so keep the codes below exactly.

### Training data (image–caption)

| Dataset | config name | Type | `data/` layout |
|---|---|---|---|
| **PathCap** (Sun et al., PathAsst) | `pathcap` | manual + prep | `data/pathcap/data.json` (223,169 entries) + `data/pathcap/images/*.jpg` (flat), then build the selection CSVs (below) into `data/pathcap/selections/`. `features.selection_path` (`{train: ..., val: ...}`) points at them. The CSV's `image_path` column is a **bare filename**; `caption` is the sub-caption. Loaded by `QuiltCaptionDataset`. |

**Building the PathCap selection.** PathCap ships one flat `data.json` with no
train/val split and no length filtering, so the split has to be defined here — this is
the pathology counterpart of `data/COCO/karpathy_test_ids.json`, not a general pattern
(COCO and Flickr30k bring their own splits, and `get_datasets` takes `selection_path`
only for the `QuiltCaptionDataset`-backed sets). The defaults reproduce the paper's
Appendix E.1 chain:

```bash
python -m src.datasets.pathcap_selection --out-dir data/pathcap/selections
# 223,169 entries -> 1,351 captions over 128 tokens dropped -> 221,818
#                 -> seed 42 -> train 220,318 / val 1,500
python -m src.datasets.pathcap_selection --verify data/pathcap/selections   # byte-exact check
```

The `le128` in the filename is the caption-length filter (counted **with** special
tokens under the text backbone's tokenizer, so token-level training never truncates)
and `seed42` is the held-out split; change either and the filename changes with it.

### Zero-shot classification eval

| Dataset | config name | Classes | `data/` layout / source |
|---|---|---|---|
| **NCT-CRC-HE** | `crc100k` | 9 | [Zenodo 1214456](https://zenodo.org/records/1214456) → `data/crc100k/CRC-VAL-HE-7K/<CODE>/` (7,180 eval patches; `ADI BACK DEB LYM MUC MUS NORM STR TUM`). Optional train pool `data/crc100k/NCT-CRC-HE-100K/<CODE>/`; absent → eval is reused. |
| **SICAPv2** | `sicap` | 4 | [Mendeley Data 9xxm58dvs3](https://data.mendeley.com/datasets/9xxm58dvs3) → `data/sicap/eval/{benign,g3,g4,g5}/`. Build it from the official **test** partition: `SICAPv2/partition/Test/Test.xlsx` has one-hot columns `NC G3 G4 G5` over 2,122 rows (644 / 393 / 853 / 232) naming files in `SICAPv2/images/`; copy or link each into the matching folder (`NC`→`benign`). The `G4C` (cribriform) column is a G4 sub-type, not a 5th class — ignore it. Optional `data/sicap/train/` from `Train.xlsx` the same way. |
| **LC25000 — lung** | `lc25000_lung` | 3 | `data/lc25000/lung/{aca,n,scc}/` (15,000) |
| **LC25000 — colon** | `lc25000_colon` | 2 | `data/lc25000/colon/{aca,n}/` (10,000) |
| **LC25000 — 5-way** | `lc25000` | 5 | `data/lc25000/all5/` holding five **directory symlinks** into the two trees above, so no image is duplicated: `colon_aca → ../colon/aca`, `colon_n → ../colon/n`, `lung_aca → ../lung/aca`, `lung_n → ../lung/n`, `lung_scc → ../lung/scc` (25,000). The link names sort to `lc25000_colon`'s labels followed by `lc25000_lung`'s, which is exactly `DATASETS_TO_CLASSES["lc25000"]`. |

**Building the LC25000 trees.** The HF release ships parquet, not images:

```bash
HF_HUB_DISABLE_XET=1 huggingface-cli download 1aurent/LC25000 \
    --repo-type dataset --local-dir data/lc25000
```

Then unpack `data/lc25000/data/*.parquet` into the ImageFolder tree, writing each row
to `data/lc25000/<ORGAN>/<CODE>/`, where `ORGAN` comes from the `organ` column
(`0 → lung`, `1 → colon`) and `CODE` from `label` (`0 → n` benign, `1 → aca`
adenocarcinoma, `2 → scc` squamous cell carcinoma; the images are in the `image`
column as JPEG bytes). Colon has no `scc`, so that folder ends up empty — remove it,
or ImageFolder will count a phantom 3rd class. Finally create the `all5/` symlinks.

### Prompts and metrics

- All five use CONCH's official **22 histopathology templates**
  (`_HISTO_TEMPLATES_22`); per-class **synonym** ensembling is opt-in via
  `evaluation.use_synonyms` (see `configs/default.yaml`) and is defined for all five
  in `DATASETS_TO_SYNONYMS`.
- `top1_kappa_quadratic` (quadratic-weighted Cohen's kappa) is computed for every
  zero-shot dataset but is **only meaningful for SICAP**, whose label index order is
  the ordinal Gleason order. Do not report it on the nominal benchmarks.

---

## Segmentation and grounding datasets (separate CLIs)

`src.eval` never loads these. Zero-shot segmentation and phrase grounding are their
own entry points and take their **own data roots**, so unlike everything above these
paths are not resolved through `paths.data_path` — pass them explicitly.

### Zero-shot segmentation

```bash
python -m src.evaluation.zero_shot_segmentation \
    --config <yaml> --checkpoint <ckpt> --layer-img 23 --layer-txt 24 \
    --dataset voc2012 --data-root data/pascal_voc \
    --methods anchor_codebook,direct_cosine --text-strategies raw,ensemble
```

The flag is `--config`, **not** `--config_path` (the grounding CLI below uses
`--config_path` — they differ). `--data-root` is per dataset; its default
`data/pascal_voc` only fits `voc2012`.

| `--dataset` | `--data-root` | layout | eval set | classes |
|---|---|---|---|---|
| `voc2012` | `data/pascal_voc` | torchvision `VOCSegmentation(year=2012, image_set="val")` → `VOCdevkit/VOC2012/{JPEGImages,SegmentationClass,ImageSets/Segmentation/val.txt}`; `--download` fetches it | 1,449 | 1 + 20 |
| `pascal_context` | `data/pascal_context` | `images/` (symlink or copy of `VOCdevkit/VOC2010/JPEGImages`), `trainval/*.mat` (Stanford Context release), `labels.txt` (raw-label → name map), `val.txt` (one image id per line) | the ids listed in `val.txt` | 1 + 59 |
| `ade20k` | `data/ade20k` | unzip `ADEChallengeData2016.zip` → `ADEChallengeData2016/{images,annotations}/validation/` | 2,000 | 1 + 150 |

- **`val.txt` is load-bearing for `pascal_context`.** If it is missing the loader
  logs a warning and enumerates *every* `.mat` under `trainval/` (10,103 images) —
  the unofficial "all trainval" protocol, not the Context-59 val split. Check that
  log line before reporting a Context number.
- `pascal_context` reads `labels.txt`, not the `59_labels.txt` named in the class
  docstring; the public release ships both. Without `labels.txt` the 460 → 59
  remapping is skipped (another warning) and the raw labels, which run to 459, are
  cast to `uint8` — they wrap mod 256 onto arbitrary ids, many of them inside the
  valid 0–59 range, so the masks still look well-formed and the mIoU is meaningless.
- `pascal_context` needs `scipy` for the `.mat` files (deferred import — only that
  dataset pays for it).
- ADE20K's raw PNGs use label 0 = unknown, which the spec treats as ignore.

### Phrase grounding (pointing game)

```bash
python -m src.evaluation.grounding \
    --config_path <yaml> --ckpt <ckpt> --method anchor_codebook \
    --layer-img 23 --layer-txt 24 --dataset flickr30k
```

| `--dataset` | images | annotations | source |
|---|---|---|---|
| `flickr30k` *(default)* | `data/flickr30k` (also tries `images/`, `flickr30k-images/`, `flickr30k_images/`) | `data/flickr30k_entities/Sentences/<id>.txt` + `Annotations/<id>.xml`; split ids from `data/flickr30k/test.txt`, else `data/COCO/karpathy_splits/dataset_flickr30k.json` | ships with Flickr30k Entities |
| `refcoco` | `data/COCO/train2014` | `data/refcoco/<variant>_<split>.jsonl`, variants `refcoco refcocoplus refcocog` | built (below) |
| `referit` | `data/referit/images` | `data/referit/referit_<split>.jsonl` (berkeley split) | built (below) |
| `vg` | `data/visual_genome/images` | `data/visual_genome/vg_test.jsonl` | built (below) |

The three JSONL sets are built once, from their canonical public sources:

```bash
python -m src.datasets.grounding_prep refcoco --out-dir data/refcoco
python -m src.datasets.grounding_prep referit --out-dir data/referit
python -m src.datasets.grounding_prep vg --raw data/visual_genome/raw \
    --out data/visual_genome/vg_test.jsonl
```

- `vg` reads the official `region_descriptions.json` + `image_data.json` under
  `--raw`, and needs no extra packages.
- **`refcoco` and `referit` need HuggingFace `datasets`; install it in a SEPARATE
  environment.** `datasets` allows `huggingface-hub<2.0` while transformers 4.45.2
  pins `<1.0`, so an install that does not respect the existing pin can move
  `huggingface-hub` past it and break train/eval. This is a one-off prep step; the
  pipeline only reads the resulting JSONL.
- Each builder's provenance and byte-exact verification status is recorded in the
  `src/datasets/grounding_prep.py` docstring. The paper's grounding uses RefCOCOg
  (UMD test) and the RefCLEF/Berkeley test split (Appendix A.1).

---

## Other datasets supported by `get_datasets` (not in the core paper benchmark)

`get_datasets` also dispatches these (available if you want them; same
`data/`-relative convention):

- **Auto-download** (torchvision `download=True`): `food101`, `cifar10`, `flowers`,
  `mnist`, `fer2013`, `country211`, `gtsrb`.
- **Manual — ImageFolder** (`data/<name>/{train,test}/<class>/*.jpg`): `birdsnap`
  (`birdsnap/{train,test}`), `aircraft` (`aircraft/{trainval,test}`), `pets`
  (`pets/{train,test}`), `resisc45`, `kitti`.
- **Manual — other**: `cars` (torchvision `StanfordCars(download=False)`),
  `sun397` (`data/sun397/test/` ImageFolder, or torchvision partition files),
  `coco2017` (hard-coded to `/home/data/2026_COCO` — edit the path in
  `data_utils.py` if used).

---

## Notes

- **Feature caches ≠ data.** Extracted features live under
  `paths.save_path/features/*.npy` (default `./results/features`). If a cache
  exists, encoders are skipped — but the **dataset object is still built from
  `data/`** every run (labels / image paths / captions come from the df, not the
  cache). So `data/` is required even when all feature caches are present.
- **Where the requirement comes from:** `CocoCaptionDataset.__init__` opens the
  annotation JSON; `Flickr30kDataset.__init__` reads `results.csv` + `{split}.txt`;
  torchvision sets read/download under `root=data_path`.
- Which datasets a run touches is set by `features.dataset` (train) and
  `evaluation.{zero_shot_datasets,retrieval_datasets}` (eval) in the config.
