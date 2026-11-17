#!/usr/bin/env python
"""Build a Visual Genome phrase-grounding test set in the generic JSONL format
consumed by src/evaluation/grounding_refcoco.py (same pointing-game protocol as
RefCOCOg/ReferItGame). Output line schema:
    {"variant":"vg","split":"test","image_id":int,"file_name":"<id>.jpg",
     "bbox":[x,y,w,h],"sent":"<phrase>"}

Inputs (official VG, place under data/visual_genome/raw/):
  region_descriptions.json   (phrases + boxes per image)
  image_data.json            (image_id -> url, coco_id, width/height)
Download (official):
  http://visualgenome.org/static/data/dataset/region_descriptions.json.zip
  http://visualgenome.org/static/data/dataset/image_data.json.zip
Images: VG_100K / VG_100K_2 (named <image_id>.jpg), or fetched per-sample via --download-images.
"""
import argparse, json, os, random, re, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/visual_genome/raw")
ap.add_argument("--out", default="data/visual_genome/vg_test.jsonl")
ap.add_argument("--img-dir", default="data/visual_genome/images")
ap.add_argument("--n-images", type=int, default=1000, help="# images to sample for the test set")
ap.add_argument("--max-regions-per-image", type=int, default=20)
ap.add_argument("--min-phrase-words", type=int, default=2)
ap.add_argument("--min-box-frac", type=float, default=0.01, help="drop boxes < this frac of image area")
ap.add_argument("--max-box-frac", type=float, default=0.8,  help="drop near-full-image boxes")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--download-images", action="store_true", help="fetch only the sampled images via their url")
args = ap.parse_args()

raw = Path(args.raw)
img_meta = {d["image_id"]: d for d in json.load(open(raw / "image_data.json"))}
regions = json.load(open(raw / "region_descriptions.json"))   # list per image

random.seed(args.seed)
all_ids = [r["id"] if "id" in r else r["regions"][0]["image_id"] for r in regions]
# normalize: each top-level entry has image id + list of regions
def img_id(entry):
    if "id" in entry: return entry["id"]
    rs = entry.get("regions") or []
    return rs[0]["image_id"] if rs else None

entries = [e for e in regions if img_id(e) in img_meta]
random.shuffle(entries)
picked, lines = 0, []
coco_overlap = 0
Path(args.img_dir).mkdir(parents=True, exist_ok=True)
for e in entries:
    if picked >= args.n_images: break
    iid = img_id(e); meta = img_meta[iid]
    W, H = meta["width"], meta["height"]
    rs = e.get("regions") or []
    kept = []
    for r in rs:
        ph = (r.get("phrase") or "").strip()
        x, y, w, h = r.get("x"), r.get("y"), r.get("width"), r.get("height")
        if None in (x, y, w, h) or w <= 0 or h <= 0: continue
        if len(ph.split()) < args.min_phrase_words: continue
        frac = (w * h) / float(W * H + 1e-9)
        if frac < args.min_box_frac or frac > args.max_box_frac: continue
        kept.append((ph, [int(x), int(y), int(w), int(h)]))
        if len(kept) >= args.max_regions_per_image: break
    if not kept: continue
    fname = f"{iid}.jpg"
    if args.download_images:
        dst = Path(args.img_dir) / fname
        if not dst.exists():
            try: urllib.request.urlretrieve(meta["url"], dst)
            except Exception: continue
    for ph, box in kept:
        lines.append({"variant": "vg", "split": "test", "image_id": iid,
                      "file_name": fname, "bbox": box, "sent": ph})
    if meta.get("coco_id"): coco_overlap += 1
    picked += 1

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for ln in lines: f.write(json.dumps(ln) + "\n")
print(f"wrote {len(lines)} regions over {picked} images -> {args.out}")
print(f"  of the {picked} sampled images, {coco_overlap} have a coco_id "
      f"({100*coco_overlap/max(picked,1):.1f}%) -> potential COCO overlap (check train2014 ids!)")
