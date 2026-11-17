# Visual Genome phrase grounding — setup

Adds VG to the existing pointing-game harness (`src/evaluation/grounding_refcoco.py`),
same decode/upsample/argmax-in-box as RefCOCOg/ReferItGame. No harness change needed
(the generic JSONL loader + explicit `--splits test` bypass the refcoco-only VARIANT_SPLITS).

## Steps
1. Download official VG metadata into `data/visual_genome/raw/`:
   - `region_descriptions.json`  (http://visualgenome.org/static/data/dataset/region_descriptions.json.zip)
   - `image_data.json`           (http://visualgenome.org/static/data/dataset/image_data.json.zip)
2. Build the test JSONL (+ optionally fetch only the sampled images):
   `python experiments/vg_grounding/build_vg_grounding.py --n-images 1000 --download-images`
   → writes `data/visual_genome/vg_test.jsonl` and `data/visual_genome/images/<id>.jpg`.
   (Images can instead be the full VG_100K / VG_100K_2 dumps symlinked to data/visual_genome/images/.)
3. Run:
   `CKPT=<pal_ckpt> bash experiments/vg_grounding/run_vg_grounding.sh`
   → `scratch_eval/grounding_vg_pal_vg.csv` (pointing_acc).

## Notes / caveats
- bbox format: VG `x,y,width,height` maps directly to the harness `bbox=[x,y,w,h]`.
- **COCO overlap**: ~51K VG images are shared with COCO (image_data.json carries `coco_id`).
  The builder reports how many sampled images have a coco_id. If many are COCO train2014,
  VG grounding is partly **in-domain** (like RefCOCOg) — check `coco_id` vs the train2014 id
  set and label accordingly (held-out only for the non-COCO subset).
- VG has no universal official pointing-game split; this is a **seeded (42) sample** of
  N images with region phrases/boxes (filtered: ≥2-word phrase, 1–80% box area,
  ≤20 regions/image). Record N + seed + filters in the paper.

## Status in this working copy (2026-10-28)
- ✅ **Harness validated for the `vg` variant** — `grounding_refcoco.py --variants vg --splits test`
  parsed `vg/test: 19887 expressions` and ran end-to-end (no code change needed).
- ✅ **Metadata downloaded + test JSONL built**: `data/visual_genome/raw/{image_data,region_descriptions}.json`
  (108,077 imgs); `data/visual_genome/vg_test.jsonl` = 1,000 sampled imgs / 19,887 regions (seed 42).
- ✅ **COCO-overlap computed**: 47.6% of all VG imgs carry a coco_id; in our 1,000-img sample,
  314 (31.4%) are in our **COCO train2014 training set** → VG grounding is ~1/3 **in-domain**,
  ~2/3 held-out. Report per-subset or label accordingly.
- ⚠ **Images NOT fetched here**: the official image host `cs.stanford.edu/people/rak248/VG_100K(_2)`
  is **unreachable from this sandbox** (connection refused). washington (metadata) and huggingface.co
  ARE reachable. To produce numbers: run on a machine with image access, OR symlink an existing
  VG_100K / VG_100K_2 dump to `data/visual_genome/images/`, OR pull images from a HF VG mirror.
  Then: `CKPT=<pal_ckpt> bash experiments/vg_grounding/run_vg_grounding.sh`.
