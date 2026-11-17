"""Dump per-pair anchor specialization/reuse data (paper Fig 7 / "Fig.6" in the guide).

Recreates the ``anchor_qualitative/`` data package from a checkpoint. The original
extraction ran in a git-excluded ``sources/`` tree (see
``anchor_qualitative/mock_template/anchor_qualitative_data_guide.md``) so no code was
committed; this reconstructs it from the committed PAL forward path (same per-patch
descriptor route as grounding/segmentation). Per the guide, for each image-caption pair:

  visual_similarity [K, H, W]  patch-anchor cosine (image anchors A_v)
  text_similarity   [K, N]     token-anchor cosine (text anchors A_t)
  visual_attention  [K, H, W]  CAP softmax over patches (sim / tau)
  text_attention    [K, N]     CAP softmax over tokens  (sim / tau)

Verify against the existing pairs:
  python -m src.evaluation.anchor_specialization_dump \
    --config_path configs/pal/vitl_roberta/token_k512.yaml \
    --ckpt "migrated/.../polished-firefly-177/(23, 24)_nan/checkpoints/checkpoint-epoch373.pth" \
    --from-existing anchor_qualitative/data/anchors --out scratch_eval/fig7_repro --verify
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.evaluation.zero_shot_segmentation import (
    build_language_encoder,
    build_vision_encoder,
    load_config,
)
from src.utils.checkpoint import load_alignment_layer

IMAGE_DIRS = {
    "Flickr30k": ["data/flickr30k/images", "data/flickr30k_entities/images", "data/flickr30k"],
    "COCO": ["data/coco/images/val2014", "data/coco/val2017", "data/coco/images"],
}


def _find_image(dataset, image_id):
    for d in IMAGE_DIRS.get(dataset, []):
        for stem in (image_id, f"COCO_val2014_{int(image_id):012d}" if image_id.isdigit() else image_id):
            for ext in (".jpg", ".png", ".jpeg"):
                p = Path(d) / f"{stem}{ext}"
                if p.exists():
                    return p
    raise FileNotFoundError(f"{dataset} image {image_id} not found under {IMAGE_DIRS.get(dataset)}")


@torch.no_grad()
def dump_pair(image_path, caption, *, alignment_image, alignment_text,
              vision_model, image_transform, language_model, tokenizer,
              layer_img, layer_txt, device):
    tau_v = float(getattr(alignment_image, "pool_temperature", 0.03))
    tau_t = float(getattr(alignment_text, "pool_temperature", 0.03))
    A_v = F.normalize(alignment_image.anchors.float().to(device), dim=-1)  # (K, Dimg)
    A_t = F.normalize(alignment_text.anchors.float().to(device), dim=-1)   # (K, Dtxt)
    n_prefix = int(getattr(vision_model, "num_prefix_tokens", 1))
    projector = getattr(alignment_image, "projector", None)               # None for projection-free PAL

    # --- image side (raw patch-anchor cosine, i.e. PAL's sim BEFORE _postprocess
    # L2-norm, matching the existing pairs' [-0.16,0.19] range; CLS/register dropped) ---
    pil = Image.open(image_path).convert("RGB")
    img_t = image_transform(pil).unsqueeze(0).float().to(device)
    lvm_out = vision_model(img_t)
    feats = lvm_out[list(lvm_out.keys())[layer_img]].squeeze(0)            # (T, Dimg)
    z = feats[n_prefix:, :].to(device).float()                            # (P, Dimg) raw patches
    if projector is not None:
        z = projector(z)
    sim_v = F.normalize(z, dim=-1) @ A_v.T                                # (P, K) raw cosine
    attn_v = torch.softmax(sim_v / tau_v, dim=0)                          # CAP softmax over patches
    P, K = sim_v.shape
    h = int(round(math.sqrt(P)))
    if h * h != P:
        raise RuntimeError(f"non-square patch grid P={P}")
    vis_sim = sim_v.T.reshape(K, h, h).cpu().numpy()                      # row-major
    vis_attn = attn_v.T.reshape(K, h, h).cpu().numpy()

    # --- text side (token-level, special tokens kept, matching existing pairs) ---
    enc = tokenizer(caption, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc.pop("special_tokens_mask", None)
    ids = enc["input_ids"]
    out = language_model(input_ids=ids.to(device),
                         attention_mask=enc["attention_mask"].to(device))
    hs = out.hidden_states[layer_txt][0].float()                         # (N, Dtxt)
    sim_t = F.normalize(hs, dim=-1) @ A_t.T                               # (N, K)
    attn_t = torch.softmax(sim_t / tau_t, dim=0)                         # softmax over tokens
    txt_sim = sim_t.T.cpu().numpy()                                      # (K, N)
    txt_attn = attn_t.T.cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(ids[0].tolist())

    return {
        "visual_similarity": vis_sim, "visual_attention": vis_attn,
        "text_similarity": txt_sim, "text_attention": txt_attn,
        "caption": {"caption": caption, "tokens": tokens, "offset_mapping": offsets},
        "grid": h,
    }


def _save(outdir, res):
    outdir.mkdir(parents=True, exist_ok=True)
    for k in ("visual_similarity", "visual_attention", "text_similarity", "text_attention"):
        np.save(outdir / f"{k}.npy", res[k])
    json.dump(res["caption"], open(outdir / "caption.json", "w"))


def _cmp(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return f"SHAPE {a.shape} vs {b.shape}"
    d = np.abs(a - b).max()
    c = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    return f"max|Δ|={d:.4f} corr={c:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config_path", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layer-img", type=int, default=23)
    p.add_argument("--layer-txt", type=int, default=24)
    p.add_argument("--from-existing", help="dir of pair_*/ to reproduce (reads metadata+caption)")
    p.add_argument("--out", default="scratch_eval/fig7_repro")
    p.add_argument("--verify", action="store_true", help="compare against existing npys")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config_path)
    vision_model, image_transform, _ = build_vision_encoder(cfg, device)
    language_model, tokenizer = build_language_encoder(cfg, device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    alignment_image = load_alignment_layer(ckpt["alignment_image"], "image", device)
    alignment_text = load_alignment_layer(ckpt["alignment_text"], "text", device)

    src = Path(args.from_existing)
    pairs = sorted(d for d in src.iterdir() if d.is_dir() and d.name.startswith("pair_"))
    print(f"reproducing {len(pairs)} pairs from {src}")
    for pd in pairs:
        meta = json.load(open(pd / "metadata.json"))
        cap = json.load(open(pd / "caption.json"))["caption"]
        img_path = _find_image(meta["dataset"], str(meta["image_id"]))
        res = dump_pair(
            img_path, cap, alignment_image=alignment_image, alignment_text=alignment_text,
            vision_model=vision_model, image_transform=image_transform,
            language_model=language_model, tokenizer=tokenizer,
            layer_img=args.layer_img, layer_txt=args.layer_txt, device=device,
        )
        outdir = Path(args.out) / pd.name
        _save(outdir, res)
        line = f"  {pd.name} ({meta['dataset']} {meta['image_id']}): grid={res['grid']}"
        if args.verify:
            for k in ("visual_similarity", "visual_attention", "text_similarity", "text_attention"):
                old = pd / f"{k}.npy"
                if old.exists():
                    line += f" | {k.split('_')[0][:3]}.{k.split('_')[1][:3]} {_cmp(np.load(old), res[k])}"
        print(line, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
