"""Pointing-game evaluation on RefCOCO / RefCOCO+ / RefCOCOg.

Mirrors ``src/evaluation/grounding.py`` (Flickr30k Entities) exactly — same
method factory (``build_method``), the same per-patch / text descriptors
(``get_patch_features`` / ``get_text_features``), the same decode step
(per-patch L2-norm + cosine), the same plain-square-resize image transform, and
the same pointing-game core (upsample the patch-level similarity map to the
original (H, W), take the argmax pixel, count a HIT if it lands inside the
ground-truth box). ``pointing_acc = hits / total_expressions``.

The ONLY differences vs the Flickr script are (a) the dataset loader — RefCOCO
referring-expression annotations as JSONL, one line per expression — and (b)
each item carries a single referring sentence + a single GT box
``[x, y, w, h]`` in original image-pixel coords (COCO native), so a hit is
``x <= px <= x+w and y <= py <= y+h``.

Annotations are built by scratchpad/build_refcoco_anns.py from the jxu124
refcoco/+/g parquet mirrors; images are the COCO train2014 set (all three
variants use train2014). Each line:
  {variant, split, image_id, file_name, bbox=[x,y,w,h], sent, ref_id, sent_id}

Usage (PAL, matching the Flickr PAL run):
    CUDA_VISIBLE_DEVICES=0 python -m src.evaluation.grounding_refcoco \
        --config_path configs/pal/vitl_roberta/token_k512.yaml \
        --ckpt <checkpoint.pth> --method anchor_codebook --label pal \
        --layer-img 23 --layer-txt 24 --text-strategy raw \
        --image-root data/COCO/train2014 --ann-dir data/refcoco \
        --out_csv scratch_eval/grounding_refcoco_pal.csv

Swap --config_path / --ckpt / --method to run fa / sail / linear / mlp later.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from tqdm import tqdm

from src.evaluation.grounding import _decode_sim
from src.evaluation.zero_shot_segmentation import (
    build_language_encoder,
    build_method,
    build_vision_encoder,
    get_text_templates,
    load_config,
)
from src.utils.checkpoint import load_alignment_layer

# variant -> list of (split, jsonl basename)
VARIANT_SPLITS = {
    "refcoco": ["val", "testA", "testB"],
    "refcocoplus": ["val", "testA", "testB"],
    "refcocog": ["val", "test"],
}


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


def evaluate_pointing_refcoco(
    method, vision_model, image_transform, tokenizer, language_model,
    layer_img, layer_txt, image_root, items, device,
    text_strategy="raw", max_images=None, verbose_n=0,
):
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
        W, H = pil.size
        img_t = image_transform(pil).unsqueeze(0).float().to(device)
        with torch.no_grad():
            lvm_out = vision_model(img_t)
            layer_key = list(lvm_out.keys())[layer_img]
            feats = lvm_out[layer_key].squeeze(0)  # (T, D)
            patch_feats = method.get_patch_features(feats, device, n_prefix).float()

            text_feats = method.get_text_features(
                classnames=[s for s, _ in exprs],
                templates=templates, tokenizer=tokenizer,
                language_model=language_model, layer_txt=layer_txt, device=device,
            )
            text_feats = F.normalize(text_feats.float().to(device), dim=-1)

            sim = _decode_sim(patch_feats, text_feats)  # (P, N)
        P, N = sim.shape
        h = int(round(math.sqrt(P)))
        if h * h != P:
            raise RuntimeError(f"non-square patch grid: P={P}")
        maps = sim.T.reshape(N, 1, h, h).float()
        maps = F.interpolate(maps, size=(H, W), mode="bilinear", align_corners=False)
        flat = maps.reshape(N, H * W)
        arg = flat.argmax(dim=1).cpu().numpy()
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


def main():
    p = argparse.ArgumentParser(description="RefCOCO/+/g pointing-game eval")
    p.add_argument("--config_path", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--method", required=True,
                   help="anchor_codebook | fa | linear_perpatch | ...")
    p.add_argument("--label", default="")
    p.add_argument("--layer-img", type=int, default=23)
    p.add_argument("--layer-txt", type=int, default=24)
    p.add_argument("--text-strategy", default="raw", choices=["raw", "ensemble"])
    p.add_argument("--image-root", default="data/COCO/train2014")
    p.add_argument("--ann-dir", default="data/refcoco")
    p.add_argument("--variants", nargs="+", default=["refcoco", "refcocoplus", "refcocog"])
    p.add_argument("--splits", nargs="+", default=None,
                   help="restrict to these split names (default: all per variant)")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--verbose-n", type=int, default=0,
                   help="print this many (expr,box,argmax,hit) rows for sanity")
    p.add_argument("--out_csv", default=None)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config_path)

    vision_model, image_transform, _ = build_vision_encoder(cfg, device)
    language_model, tokenizer = build_language_encoder(cfg, device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    alignment_image = load_alignment_layer(ckpt["alignment_image"], "image", device)
    alignment_text = load_alignment_layer(ckpt["alignment_text"], "text", device)
    if args.method == "map_perpatch":
        from src.evaluation.zero_shot_segmentation_map import MAPPerPatchMethod
        method = MAPPerPatchMethod(alignment_image, alignment_text)
    else:
        method = build_method(args.method, alignment_image, alignment_text, cfg)

    rows_out = []
    for variant in args.variants:
        splits = args.splits or VARIANT_SPLITS[variant]
        for split in splits:
            ann_path = Path(args.ann_dir) / f"{variant}_{split}.jsonl"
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
                args.layer_img, args.layer_txt, args.image_root, items, device,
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
