"""Phrase-grounding pointing-game evaluation (Flickr30k Entities + RefCOCO/+/g).

Reuses the zero-shot-segmentation CLI's method / encoder infrastructure so the
per-patch descriptors (``get_patch_features``) and text descriptors
(``get_text_features``) are produced exactly as in segmentation, and the same
decode step (per-patch L2-norm + cosine). The only differences between the two
grounding sets are the dataset loader and the box format — the model forward,
decode, upsample and argmax are shared (``_argmax_pixels``).

Metric (pointing game, Akbari et al., CVPR 2019): for each annotated phrase we
build a patch-level phrase-image similarity map, upsample it to the original
image resolution (bilinear, matching the segmentation CLI), take the argmax
pixel, and count a hit if that point falls inside a ground-truth box.
``pointing_acc = hits / total_phrases``.

The image transform is a plain square resize with no crop (from
``build_vision_encoder``), so upsampling the h x w response back to the original
(H, W) aligns the argmax point with the original-coordinate boxes.

- ``--dataset flickr30k`` (default): Flickr30k Entities. Phrases parsed from the
  Sentences files, boxes from the Annotations XML (an entity may own several
  boxes; a hit counts if the argmax lands in ANY of them).
- ``--dataset {refcoco,referit,vg}``: RefCOCO/+/g, ReferItGame, or Visual Genome
  as JSONL (one line per expression), each a single sentence + single GT box
  ``[x, y, w, h]`` in original-image pixel coords. Built by
  ``python -m src.datasets.grounding_prep {refcoco,referit,vg}``. Images are COCO
  train2014 (refcoco), RefCLEF/SAIAPR (referit), or VG_100K (vg).

Usage:
    # Flickr30k Entities
    python -m src.evaluation.grounding \
        --config_path configs/pal/vitl_roberta/token_k512.yaml \
        --ckpt <checkpoint.pth> --method anchor_codebook --label pal \
        --layer-img 23 --layer-txt 24 [--text-strategy raw] [--out_csv <path>]

    # RefCOCO/+/g  (or --dataset referit / --dataset vg; defaults per dataset)
    python -m src.evaluation.grounding --dataset refcoco \
        --config_path configs/pal/vitl_roberta/token_k512.yaml \
        --ckpt <checkpoint.pth> --method anchor_codebook --label pal \
        --layer-img 23 --layer-txt 24 \
        --out_csv scratch_eval/grounding_refcoco_pal.csv
"""
import argparse
import csv
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from tqdm import tqdm

from src.evaluation.zero_shot_segmentation import (
    build_language_encoder,
    build_method,
    build_vision_encoder,
    get_text_templates,
    load_config,
)
from src.utils.checkpoint import load_alignment_layer

# [/EN#123/people A young boy]  ->  (entity_id="123", phrase="A young boy")
_PHRASE_RE = re.compile(r"\[/EN#(\d+)/[^ \]]+((?:/[^ \]]+)*) ([^\]]+)\]")

# JSONL-based grounding variants and their split basenames (<variant>_<split>.jsonl).
# RefCOCO/+/g, ReferItGame and Visual Genome all share one loader + pointing core.
VARIANT_SPLITS = {
    "refcoco": ["val", "testA", "testB"],
    "refcocoplus": ["val", "testA", "testB"],
    "refcocog": ["val", "test"],
    "referit": ["test", "val"],
    "vg": ["test"],
}

# Per --dataset defaults for the JSONL path (image dir + annotation dir + the
# variants to sweep). Overridable with --image-root / --ann-dir / --variants.
JSONL_DATASET_DEFAULTS = {
    "refcoco": dict(image_root="data/COCO/train2014", ann_dir="data/refcoco",
                    variants=["refcoco", "refcocoplus", "refcocog"]),
    "referit": dict(image_root="data/referit/images", ann_dir="data/referit",
                    variants=["referit"]),
    "vg": dict(image_root="data/visual_genome/images", ann_dir="data/visual_genome",
               variants=["vg"]),
}


# --------------------------------------------------------------------------- #
# Flickr30k Entities loaders
# --------------------------------------------------------------------------- #
def parse_phrases(sentences_path: Path):
    """Return a list of (entity_id, phrase_text) over all 5 sentences."""
    phrases = []
    with open(sentences_path, encoding="utf-8") as f:
        for line in f:
            for m in _PHRASE_RE.finditer(line):
                phrases.append((m.group(1), m.group(3).strip()))
    return phrases


def parse_boxes(annotation_path: Path):
    """Return (boxes: {entity_id -> [(x1,y1,x2,y2), ...]}, width, height).

    A single <object> may carry several <name> tags (a box shared by multiple
    entities) and an entity may span several <object> tags (multiple boxes).
    Objects without a <bndbox> (scene / nobndbox entities) contribute no box.
    """
    root = ET.parse(annotation_path).getroot()
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    boxes: dict[str, list] = {}
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        box = (
            int(bnd.find("xmin").text), int(bnd.find("ymin").text),
            int(bnd.find("xmax").text), int(bnd.find("ymax").text),
        )
        for name in obj.findall("name"):
            boxes.setdefault(name.text, []).append(box)
    return boxes, width, height


def _find_image(image_root: Path, image_id: str) -> Path:
    for cand in (
        image_root / f"{image_id}.jpg",
        image_root / "flickr30k-images" / f"{image_id}.jpg",
        image_root / "flickr30k_images" / f"{image_id}.jpg",
        image_root / "images" / f"{image_id}.jpg",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"image {image_id}.jpg not found under {image_root}")


def load_test_ids(split_json: Path, split: str = "test"):
    data = json.load(open(split_json))
    ids = []
    for im in data["images"]:
        if im["split"] == split:
            ids.append(Path(im["filename"]).stem)
    return ids


def load_ids_from_txt(split_file: Path):
    """One image id (or filename) per line — the Flickr30k Entities test split."""
    return [Path(l.strip()).stem for l in open(split_file) if l.strip()]


# --------------------------------------------------------------------------- #
# RefCOCO/+/g loaders
# --------------------------------------------------------------------------- #
def load_items(ann_path: Path):
    """Return list of expression dicts for one jsonl split file."""
    items = []
    with open(ann_path) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def group_by_image(items):
    """file_name -> list of (sent, bbox[x,y,w,h]) so each image is encoded once."""
    g = defaultdict(list)
    for it in items:
        g[it["file_name"]].append((it["sent"], it["bbox"]))
    return g


# --------------------------------------------------------------------------- #
# Shared pointing-game core
# --------------------------------------------------------------------------- #
def _decode_sim(patch_feats, text_feats):
    """(P, D_m), (N, D_m) -> (P, N) cosine, matching the seg decode step:
    L2-normalize the per-patch descriptor and dot with the (already-normalized)
    text descriptors."""
    return F.normalize(patch_feats, dim=-1) @ text_feats.T


@torch.no_grad()
def _argmax_pixels(method, vision_model, image_transform, tokenizer, language_model,
                   layer_img, layer_txt, templates, pil, phrase_texts, n_prefix, device):
    """Encode one image + its phrases, decode the per-patch similarity, upsample to
    the original (H, W) and return (argmax_pixel_index_per_phrase, W, H).

    This is the shared core of both grounding sets — only the per-phrase box lookup
    and hit test differ downstream.
    """
    W, H = pil.size
    img_t = image_transform(pil).unsqueeze(0).float().to(device)
    lvm_out = vision_model(img_t)
    layer_key = list(lvm_out.keys())[layer_img]
    feats = lvm_out[layer_key].squeeze(0)  # (T, D)
    patch_feats = method.get_patch_features(feats, device, n_prefix).float()

    text_feats = method.get_text_features(
        classnames=list(phrase_texts),
        templates=templates, tokenizer=tokenizer,
        language_model=language_model, layer_txt=layer_txt, device=device,
    )
    text_feats = F.normalize(text_feats.float().to(device), dim=-1)

    sim = _decode_sim(patch_feats, text_feats)  # (P, N)
    P, N = sim.shape
    h = int(round(math.sqrt(P)))
    if h * h != P:
        raise RuntimeError(f"non-square patch grid: P={P}")
    # (N, 1, h, h) -> upsample to original (H, W) -> argmax pixel per phrase
    maps = sim.T.reshape(N, 1, h, h).float()
    maps = F.interpolate(maps, size=(H, W), mode="bilinear", align_corners=False)
    arg = maps.reshape(N, H * W).argmax(dim=1).cpu().numpy()
    return arg, W, H


def evaluate_pointing(
    method, vision_model, image_transform, tokenizer, language_model,
    layer_img, layer_txt, image_root, entities_root, image_ids, device,
    text_strategy="raw", max_images=None,
):
    """Flickr30k Entities: phrases/boxes per image from Sentences + Annotations."""
    templates = get_text_templates(text_strategy)
    n_prefix = int(getattr(vision_model, "num_prefix_tokens", 1))
    ids = image_ids if max_images is None else image_ids[:max_images]

    hits = 0
    total = 0
    n_images = 0
    for image_id in tqdm(ids, desc=f"ground/{method.name}", file=os.sys.stdout):
        ann_path = Path(entities_root) / "Annotations" / f"{image_id}.xml"
        sent_path = Path(entities_root) / "Sentences" / f"{image_id}.txt"
        if not ann_path.exists() or not sent_path.exists():
            continue
        boxes, _, _ = parse_boxes(ann_path)
        phrases = [(eid, txt) for eid, txt in parse_phrases(sent_path) if eid in boxes]
        if not phrases:
            continue

        pil = Image.open(_find_image(Path(image_root), image_id)).convert("RGB")
        arg, W, H = _argmax_pixels(
            method, vision_model, image_transform, tokenizer, language_model,
            layer_img, layer_txt, templates, pil, [txt for _, txt in phrases],
            n_prefix, device,
        )
        for j, (eid, _) in enumerate(phrases):
            y, x = divmod(int(arg[j]), W)
            hit = any(x1 <= x <= x2 and y1 <= y <= y2 for (x1, y1, x2, y2) in boxes[eid])
            hits += int(hit)
            total += 1
        n_images += 1

    acc = hits / total if total else 0.0
    return {"pointing_acc": acc, "hits": hits, "total": total, "images": n_images}


def evaluate_pointing_refcoco(
    method, vision_model, image_transform, tokenizer, language_model,
    layer_img, layer_txt, image_root, items, device,
    text_strategy="raw", max_images=None, verbose_n=0,
):
    """RefCOCO/+/g: one expression = one sentence + one GT box [x, y, w, h]."""
    templates = get_text_templates(text_strategy)
    n_prefix = int(getattr(vision_model, "num_prefix_tokens", 1))

    by_image = group_by_image(items)
    file_names = list(by_image.keys())
    if max_images is not None:
        file_names = file_names[:max_images]

    hits = 0
    total = 0
    n_images = 0
    printed = 0
    for fname in tqdm(file_names, desc=f"ground/{method.name}", file=os.sys.stdout):
        img_path = Path(image_root) / fname
        if not img_path.exists():
            continue
        exprs = by_image[fname]  # list of (sent, bbox)
        pil = Image.open(img_path).convert("RGB")
        arg, W, H = _argmax_pixels(
            method, vision_model, image_transform, tokenizer, language_model,
            layer_img, layer_txt, templates, pil, [s for s, _ in exprs],
            n_prefix, device,
        )
        for j, (sent, bbox) in enumerate(exprs):
            py, px = divmod(int(arg[j]), W)
            x, y, w, bh = bbox
            x1, y1, x2, y2 = x, y, x + w, y + bh
            hit = (x1 <= px <= x2) and (y1 <= py <= y2)
            hits += int(hit)
            total += 1
            if printed < verbose_n:
                logger.info(
                    f"  [{fname} {W}x{H}] '{sent}' box=[x{x:.0f},y{y:.0f},"
                    f"w{w:.0f},h{bh:.0f}] -> argmax px=({px},{py}) hit={hit}"
                )
                printed += 1
        n_images += 1

    acc = hits / total if total else 0.0
    return {"pointing_acc": acc, "hits": hits, "total": total, "images": n_images}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_method(args, cfg, device):
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    alignment_image = load_alignment_layer(ckpt["alignment_image"], "image", device)
    alignment_text = load_alignment_layer(ckpt["alignment_text"], "text", device)
    if args.method == "map_perpatch":
        # MAP/MHA (AttnPoolAlignmentLayer) has no native per-patch rep; reuse the
        # seg CLI's value-head descriptor (attention skipped). Same get_patch_features
        # / get_text_features interface as the other methods, so pointing-game is identical.
        from src.evaluation.zero_shot_segmentation_map import MAPPerPatchMethod
        return MAPPerPatchMethod(alignment_image, alignment_text)
    return build_method(args.method, alignment_image, alignment_text, cfg)


def main():
    p = argparse.ArgumentParser(
        description="Pointing-game grounding eval (Flickr30k Entities / RefCOCO+/g)")
    p.add_argument("--config_path", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--method", required=True,
                   help="anchor_codebook | fa | linear_perpatch | map_perpatch | ...")
    p.add_argument("--label", default="")
    p.add_argument("--layer-img", type=int, default=23)
    p.add_argument("--layer-txt", type=int, default=24)
    p.add_argument("--text-strategy", default="raw", choices=["raw", "ensemble"])
    p.add_argument("--dataset", default="flickr30k",
                   choices=["flickr30k", "refcoco", "referit", "vg"],
                   help="flickr30k (Entities) or a JSONL set: refcoco (RefCOCO/+/g), "
                        "referit (ReferItGame), vg (Visual Genome)")
    p.add_argument("--image-root", default=None,
                   help="images dir (default per --dataset; see JSONL_DATASET_DEFAULTS)")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--out_csv", default=None)
    # Flickr30k Entities
    p.add_argument("--entities-root", default="data/flickr30k_entities")
    p.add_argument("--split-json",
                   default="data/COCO/karpathy_splits/dataset_flickr30k.json")
    p.add_argument("--split-file", default="data/flickr30k/test.txt",
                   help="Flickr30k Entities test split (one image id per line); "
                        "takes precedence over --split-json when it exists")
    # JSONL sets (refcoco / referit / vg): defaults resolved from --dataset
    p.add_argument("--ann-dir", default=None,
                   help="dir with <variant>_<split>.jsonl (default per --dataset)")
    p.add_argument("--variants", nargs="+", default=None,
                   help="variants to sweep (default per --dataset)")
    p.add_argument("--splits", nargs="+", default=None,
                   help="restrict to these split names (default: all per variant)")
    p.add_argument("--verbose-n", type=int, default=0,
                   help="refcoco only: print this many (expr,box,argmax,hit) rows")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config_path)

    vision_model, image_transform, _ = build_vision_encoder(cfg, device)
    language_model, tokenizer = build_language_encoder(cfg, device)
    method = _build_method(args, cfg, device)

    if args.dataset == "flickr30k":
        image_root = args.image_root or "data/flickr30k"
        if args.split_file and Path(args.split_file).exists():
            image_ids = load_ids_from_txt(Path(args.split_file))
        else:
            image_ids = load_test_ids(Path(args.split_json))
        logger.info(
            f"[{args.label or args.method}] method={args.method} "
            f"text={args.text_strategy} test_images={len(image_ids)}"
        )
        res = evaluate_pointing(
            method, vision_model, image_transform, tokenizer, language_model,
            args.layer_img, args.layer_txt, image_root, args.entities_root,
            image_ids, device, text_strategy=args.text_strategy,
            max_images=args.max_images,
        )
        logger.info(
            f"[{args.label or args.method}] pointing acc = {res['pointing_acc']:.4f} "
            f"({res['hits']}/{res['total']} phrases, {res['images']} images)"
        )
        if args.out_csv:
            out = Path(args.out_csv)
            out.parent.mkdir(parents=True, exist_ok=True)
            write_header = not out.exists()
            with open(out, "a", newline="") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["label", "method", "text_strategy",
                                "pointing_acc", "hits", "total", "images"])
                w.writerow([args.label, args.method, args.text_strategy,
                            f"{res['pointing_acc']:.4f}", res["hits"], res["total"],
                            res["images"]])
            logger.info(f"wrote {out}")
    else:  # JSONL grounding sets: refcoco / referit / vg
        d = JSONL_DATASET_DEFAULTS[args.dataset]
        image_root = args.image_root or d["image_root"]
        ann_dir = args.ann_dir or d["ann_dir"]
        variants = args.variants or d["variants"]
        rows_out = []
        for variant in variants:
            splits = args.splits or VARIANT_SPLITS[variant]
            for split in splits:
                ann_path = Path(ann_dir) / f"{variant}_{split}.jsonl"
                if not ann_path.exists():
                    logger.warning(f"missing {ann_path}, skipping {variant}/{split}")
                    continue
                items = load_items(ann_path)
                logger.info(
                    f"[{args.label or args.method}] {variant}/{split}: "
                    f"{len(items)} expressions"
                )
                res = evaluate_pointing_refcoco(
                    method, vision_model, image_transform, tokenizer, language_model,
                    args.layer_img, args.layer_txt, image_root, items, device,
                    text_strategy=args.text_strategy, max_images=args.max_images,
                    verbose_n=args.verbose_n,
                )
                logger.info(
                    f"[{args.label or args.method}] {variant}/{split} "
                    f"pointing acc = {res['pointing_acc']:.4f} "
                    f"({res['hits']}/{res['total']} exprs, {res['images']} images)"
                )
                rows_out.append((variant, split, res))
        if args.out_csv:
            out = Path(args.out_csv)
            out.parent.mkdir(parents=True, exist_ok=True)
            write_header = not out.exists()
            with open(out, "a", newline="") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["variant", "split", "pointing_acc",
                                "hits", "total", "images"])
                for variant, split, res in rows_out:
                    w.writerow([variant, split, f"{res['pointing_acc']:.4f}",
                                res["hits"], res["total"], res["images"]])
            logger.info(f"wrote {out}")


if __name__ == "__main__":
    main()
