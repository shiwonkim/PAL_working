"""Build phrase-grounding test sets in the generic JSONL schema consumed by
``src/evaluation/grounding.py`` (the RefCOCO/ReferItGame/VG pointing-game path).

One JSON object per line; the evaluator only needs ``file_name``, ``sent`` and
``bbox`` — ``variant``/``split``/``image_id`` are provenance and RefCOCO adds
``ref_id``/``sent_id``:

    {"variant","split","image_id","file_name","bbox":[x,y,w,h],"sent",
     "ref_id"(refcoco only),"sent_id"(refcoco only)}

``bbox`` is original-image pixel coords ``[x, y, w, h]`` (COCO-native for
RefCOCO, region box for VG, annotation box for ReferItGame). The evaluator
counts a hit when the argmax pixel falls in ``x <= px <= x+w and y <= py <= y+h``.

Three sources (each a subcommand)::

    python -m src.datasets.grounding_prep refcoco  --out-dir data/refcoco
    python -m src.datasets.grounding_prep referit  --out-dir data/referit
    python -m src.datasets.grounding_prep vg       --raw data/visual_genome/raw --out data/visual_genome/vg_test.jsonl

ENVIRONMENT: the refcoco/referit builders need HuggingFace ``datasets`` (vg does
not). Install it in a SEPARATE environment: ``datasets`` allows
``huggingface-hub<2.0`` while transformers 4.45.2 pins ``<1.0``, so an install that
does not respect the existing pin can move ``huggingface-hub`` past it and break the
train/eval pipeline. This is a one-off data-prep step; the pipeline only reads the
resulting JSONL.

Provenance / verification status (this repo is a code-only refactor copy; the
original one-off builders were lost, so refcoco/referit were reconstructed from
their canonical public sources against the schema of the already-built JSONL):

- ``vg``      — ported verbatim from the surviving ``experiments/vg_grounding``
                builder; VERIFIED to rebuild the tracked ``vg_test.jsonl``
                byte-for-byte (19,887 regions, seed 42).
- ``refcoco`` — reconstructed from the jxu124 RefCOCO/+/g parquet mirrors
                (``jxu124/refcoco`` etc., needs ``pip install datasets``).
                VERIFIED: rebuilding all 8 splits reproduces ``data/refcoco/*.jsonl``
                exactly. The box comes from ``raw_anns["bbox"]`` (COCO xywh), NOT the
                top-level ``bbox`` (xyxy); jxu124 names RefCOCO/+ testA as split
                ``"test"``. The paper's grounding uses only RefCOCOg (UMD test,
                9,602 exprs / 2,600 imgs — reproduced exactly); refcoco/+ are extra.
- ``referit`` — reconstructed from the jxu124/refclef-benchmark mirror, Berkeley
                split per the paper (Appendix A.1, 65,193 test exprs). VERIFIED:
                rebuilding berkeley test/val reproduces ``data/referit/*.jsonl``
                exactly. The sentence text is the ref's ``raw`` field (ReferItGame
                keeps original casing/typos), NOT the normalized ``sent`` field.
"""
import argparse
import json
import random
from pathlib import Path


def _write_jsonl(lines, out_path):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    print(f"wrote {len(lines)} lines -> {out}")


# --------------------------------------------------------------------------- #
# RefCOCO / RefCOCO+ / RefCOCOg  (jxu124 parquet mirrors, COCO train2014 images)
# --------------------------------------------------------------------------- #
# HF dataset id + the splits we emit per variant (matches VARIANT_SPLITS in the
# evaluator; "train" is skipped — grounding is test-only).
# variant -> (HF dataset id, [(output split name, HF split name), ...]).
# The output basename uses "val"; jxu124 names that HF split "validation".
REFCOCO_SOURCES = {
    "refcoco": ("jxu124/refcoco",
                [("val", "validation"), ("testA", "test"), ("testB", "testB")]),
    "refcocoplus": ("jxu124/refcocoplus",
                    [("val", "validation"), ("testA", "test"), ("testB", "testB")]),
    "refcocog": ("jxu124/refcocog",
                 [("val", "validation"), ("test", "test")]),
}


def build_refcoco(out_dir, variants, hf_cache=None):
    """Emit ``<variant>_<split>.jsonl`` for each RefCOCO variant/split.

    jxu124 rows carry ``image_id``, ``ref_id``, a ``sentences`` list
    ([{sent/raw, sent_id}, ...]) and both a top-level ``bbox`` in *xyxy* and the
    original COCO annotation under ``raw_anns``. We take the box from
    ``raw_anns["bbox"]`` (COCO-native ``[x, y, w, h]``) — NOT the top-level
    ``bbox`` (which is ``[x1, y1, x2, y2]``) — and expand one line per sentence.
    ``file_name`` is derived from ``image_id`` (all three variants use COCO
    train2014). Verified to reproduce ``data/refcoco/*.jsonl`` exactly.
    """
    from datasets import load_dataset  # lazy: only needed for this subcommand

    for variant in variants:
        hf_id, splits = REFCOCO_SOURCES[variant]
        for out_split, hf_split in splits:
            ds = load_dataset(hf_id, split=hf_split, cache_dir=hf_cache)
            lines = []
            for row in ds:
                image_id = int(row["image_id"])
                file_name = f"COCO_train2014_{image_id:012d}.jpg"
                bbox = [float(v) for v in json.loads(row["raw_anns"])["bbox"]]
                for s in row["sentences"]:
                    sent = (s.get("sent") or s.get("raw") or "").strip()
                    if not sent:
                        continue
                    lines.append({
                        "variant": variant, "split": out_split,
                        "image_id": image_id, "file_name": file_name,
                        "bbox": bbox, "sent": sent,
                        "ref_id": int(row["ref_id"]),
                        "sent_id": int(s.get("sent_id", -1)),
                    })
            _write_jsonl(lines, Path(out_dir) / f"{variant}_{out_split}.jsonl")


# --------------------------------------------------------------------------- #
# ReferItGame / RefCLEF  (jxu124/refclef-benchmark, Berkeley split)
# --------------------------------------------------------------------------- #
def build_referit(out_dir, splits=("test", "val"), split_by="berkeley", hf_cache=None):
    """Emit ``referit_<split>.jsonl`` from the jxu124/refclef-benchmark mirror.

    The paper (Appendix A.1) uses the **RefCLEF/Berkeley test split (65,193
    expressions)**, so ``split_by`` defaults to ``berkeley`` (HF splits
    ``refclef_berkeley_{test,val}``; ``unc`` has val/testA/testB/testC instead).

    Each HF row is one image: ``image_info`` ({id, file_name, h, w}) and a
    ``ref_list`` of refs, each ``{ann_info, ref_info}``. We take the box from
    ``ann_info["bbox"]`` (COCO-native ``[x, y, w, h]``), ``file_name`` as
    ``{image_info.id}.jpg``, and one line per sentence using the sentence's
    ``raw`` text (NOT the normalized ``sent`` field — ReferItGame keeps original
    casing/typos). The mirror also bundles decoded images; we drop that column.

    VERIFIED: rebuilding berkeley test/val reproduces ``data/referit/*.jsonl``
    exactly (65,193 / 6,333 expressions, set-identical).
    """
    from datasets import load_dataset  # lazy: only needed for this subcommand

    for out_split in splits:
        ds = load_dataset("jxu124/refclef-benchmark",
                          split=f"refclef_{split_by}_{out_split}", cache_dir=hf_cache)
        if "image" in ds.column_names:
            ds = ds.remove_columns(["image"])
        lines = []
        for row in ds:
            image_id = int(row["image_info"]["id"])
            file_name = f"{image_id}.jpg"
            for ref in row["ref_list"]:
                bbox = [float(v) for v in ref["ann_info"]["bbox"]]
                for s in (ref["ref_info"].get("sentences") or []):
                    sent = (s.get("raw") or "").strip()
                    if not sent:
                        continue
                    lines.append({
                        "variant": "referit", "split": out_split,
                        "image_id": image_id, "file_name": file_name,
                        "bbox": bbox, "sent": sent,
                    })
        _write_jsonl(lines, Path(out_dir) / f"referit_{out_split}.jsonl")


# --------------------------------------------------------------------------- #
# Visual Genome  (official region_descriptions.json + image_data.json)
# --------------------------------------------------------------------------- #
def build_vg(raw, out, img_dir, n_images=1000, max_regions_per_image=20,
             min_phrase_words=2, min_box_frac=0.01, max_box_frac=0.8,
             seed=42, download_images=False):
    """Seeded sample of VG region phrases/boxes -> grounding JSONL.

    VG has no official pointing-game split; this is a reproducible seeded sample
    (record n_images + seed + filters in any writeup). ~half of VG images carry a
    ``coco_id``; images overlapping COCO train2014 make that subset in-domain.
    """
    import urllib.request

    raw = Path(raw)
    img_meta = {d["image_id"]: d for d in json.load(open(raw / "image_data.json"))}
    regions = json.load(open(raw / "region_descriptions.json"))

    def img_id(entry):
        if "id" in entry:
            return entry["id"]
        rs = entry.get("regions") or []
        return rs[0]["image_id"] if rs else None

    entries = [e for e in regions if img_id(e) in img_meta]
    random.Random(seed).shuffle(entries)
    Path(img_dir).mkdir(parents=True, exist_ok=True)
    lines, picked, coco_overlap = [], 0, 0
    for e in entries:
        if picked >= n_images:
            break
        iid = img_id(e)
        meta = img_meta[iid]
        W, H = meta["width"], meta["height"]
        kept = []
        for r in e.get("regions") or []:
            ph = (r.get("phrase") or "").strip()
            x, y, w, h = r.get("x"), r.get("y"), r.get("width"), r.get("height")
            if None in (x, y, w, h) or w <= 0 or h <= 0:
                continue
            if len(ph.split()) < min_phrase_words:
                continue
            frac = (w * h) / float(W * H + 1e-9)
            if frac < min_box_frac or frac > max_box_frac:
                continue
            kept.append((ph, [int(x), int(y), int(w), int(h)]))
            if len(kept) >= max_regions_per_image:
                break
        if not kept:
            continue
        fname = f"{iid}.jpg"
        if download_images:
            dst = Path(img_dir) / fname
            if not dst.exists():
                try:
                    urllib.request.urlretrieve(meta["url"], dst)
                except Exception:
                    continue
        for ph, box in kept:
            lines.append({"variant": "vg", "split": "test", "image_id": iid,
                          "file_name": fname, "bbox": box, "sent": ph})
        if meta.get("coco_id"):
            coco_overlap += 1
        picked += 1

    _write_jsonl(lines, out)
    print(f"  {picked} images sampled; {coco_overlap} carry a coco_id "
          f"({100 * coco_overlap / max(picked, 1):.1f}%) -> potential COCO overlap "
          f"(check against the train2014 id set).")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("refcoco", help="RefCOCO/+/g from jxu124 parquet mirrors")
    pr.add_argument("--out-dir", default="data/refcoco")
    pr.add_argument("--variants", nargs="+", default=list(REFCOCO_SOURCES),
                    choices=list(REFCOCO_SOURCES))
    pr.add_argument("--hf-cache", default=None, help="HF datasets cache_dir")

    pt = sub.add_parser("referit", help="ReferItGame/RefCLEF from jxu124/refclef-benchmark")
    pt.add_argument("--out-dir", default="data/referit")
    pt.add_argument("--splits", nargs="+", default=["test", "val"])
    pt.add_argument("--split-by", default="berkeley", choices=["berkeley", "unc"],
                    help="RefCLEF split convention (paper uses berkeley)")
    pt.add_argument("--hf-cache", default=None, help="HF datasets cache_dir")

    pv = sub.add_parser("vg", help="Visual Genome seeded sample")
    pv.add_argument("--raw", default="data/visual_genome/raw")
    pv.add_argument("--out", default="data/visual_genome/vg_test.jsonl")
    pv.add_argument("--img-dir", default="data/visual_genome/images")
    pv.add_argument("--n-images", type=int, default=1000)
    pv.add_argument("--max-regions-per-image", type=int, default=20)
    pv.add_argument("--min-phrase-words", type=int, default=2)
    pv.add_argument("--min-box-frac", type=float, default=0.01)
    pv.add_argument("--max-box-frac", type=float, default=0.8)
    pv.add_argument("--seed", type=int, default=42)
    pv.add_argument("--download-images", action="store_true")

    args = p.parse_args()
    if args.cmd == "refcoco":
        build_refcoco(args.out_dir, args.variants, hf_cache=args.hf_cache)
    elif args.cmd == "referit":
        build_referit(args.out_dir, splits=tuple(args.splits),
                      split_by=args.split_by, hf_cache=args.hf_cache)
    elif args.cmd == "vg":
        build_vg(args.raw, args.out, args.img_dir, n_images=args.n_images,
                 max_regions_per_image=args.max_regions_per_image,
                 min_phrase_words=args.min_phrase_words,
                 min_box_frac=args.min_box_frac, max_box_frac=args.max_box_frac,
                 seed=args.seed, download_images=args.download_images)


if __name__ == "__main__":
    main()
