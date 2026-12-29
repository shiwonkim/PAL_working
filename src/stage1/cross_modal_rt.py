"""Stage 1 §4.3 — audio<->image correspondence on Flickr-SoundNet (the core test).

No audio-image pairs are used in training; this evaluates whether the images
(aligned via bl_raw's image anchors A_I0) and audio (aligned via a 3.x run's audio
anchors, which occupy the "image slot") land in a shared K-dim anchor-profile space
and so retrieve each other — the "shared text anchor bridge" claim.

MIXED LOAD (handoff §3): image anchors come from --img_ckpt (bl_raw), audio anchors
from --aud_ckpt (3.2 / 3.3c). Text is not used at eval time.

Flickr-SoundNet has no class labels, so only INSTANCE retrieval A2I/I2A R@1/5/10 +
chance (= k/N) are computed (spec §4.3's class-match P@1 / text-routed reference are
N/A). Positive pair = same row (datasets share one id-sorted pair list).

Run: CUDA_VISIBLE_DEVICES=1 python -m src.stage1.cross_modal_rt \
        --img_ckpt <bl_raw.pth> --aud_ckpt <3.2_or_3.3c.pth> [--root data/flickr_soundnet]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.data_utils import get_default_transforms
from src.datasets.flickr_soundnet import (
    build_pairs,
    FlickrSoundNetAudioDataset,
    FlickrSoundNetImageDataset,
)
from src.features.feature_store import FeatureStore
from src.features.feature_spec import FeatureSpec
from src.utils.checkpoint import load_alignment_layer
from src.utils.yaml_loader import Loader, merge_dicts

DEV = torch.device("cuda")


@torch.no_grad()
def profiles(layer, feats, mask=None, bs=256):
    """Alignment forward over cached token features -> (N, K) L2-normed profile."""
    out = []
    for i in range(0, feats.shape[0], bs):
        z = feats[i : i + bs].float().to(DEV)
        m = None if mask is None else mask[i : i + bs].to(DEV)
        out.append(layer(z, m).cpu())
    return torch.cat(out, 0)


@torch.no_grad()
def instance_recall(q, g, ks=(1, 5, 10)):
    """1:1 instance retrieval: query row i's positive is gallery row i.

    Returns R@k = fraction of queries whose true partner is in the top-k. q, g are
    (N, K) L2-normed profiles (q @ g.T is cosine similarity).
    """
    n = q.shape[0]
    sim = q.to(DEV) @ g.to(DEV).T                      # (N, N)
    order = sim.argsort(dim=1, descending=True)
    truth = torch.arange(n, device=DEV).unsqueeze(1)
    ranks = (order == truth).float().argmax(dim=1)     # rank (0-based) of true partner
    return {k: (ranks < k).float().mean().item() for k in ks}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img_ckpt", required=True, help="bl_raw checkpoint (image anchors A_I0)")
    p.add_argument("--aud_ckpt", required=True, help="3.2/3.3c checkpoint (audio anchors, image slot)")
    p.add_argument("--root", default="data/flickr_soundnet")
    p.add_argument("--config_path", default="configs/pal/vitl_qwen25/audio_txtfix.yaml",
                   help="supplies model names / img_size / clip_seconds for extraction")
    p.add_argument("--img_layer", type=int, default=23, help="DINOv2 image layer")
    p.add_argument("--aud_layer", type=int, default=12, help="BEATs audio layer")
    p.add_argument("--label", default="")
    args = p.parse_args()

    cfg = yaml.load(open(args.config_path), Loader)
    cfg = merge_dicts(cfg.get("defaults", {}), cfg.get("overrides", {}))

    df = build_pairs(args.root)
    print(f"[flickr] pairs={len(df)}  (image+audio, id-sorted; chance R@1={1/len(df):.4%})")

    fs = FeatureStore(Path(cfg["paths"]["save_path"]), DEV, cfg)

    # --- image features (DINOv2), pre-set the 224 transform like the image eval path ---
    img_ds = FlickrSoundNetImageDataset(df=df, transform=get_default_transforms())
    img_ds.name = "flickr_soundnet"
    img_spec = FeatureSpec.for_retrieval(cfg, "image", layer_index=args.img_layer)
    img_feats = fs.get_image_features(
        loader=DataLoader(img_ds, batch_size=cfg["features"]["batch_size"], shuffle=False,
                          num_workers=cfg["features"]["num_workers"]),
        lvm_model_name=cfg["alignment"]["lvm_model_name"],
        suffix=img_spec.cache_suffix("eval"), pool=img_spec.pool,
        layer_index=img_spec.layer_index, allow_image_dedup=False,
    )

    # --- audio features (BEATs); clips ~20s >= clip_seconds -> crop only, mask all-valid ---
    aud_ds = FlickrSoundNetAudioDataset(df=df)
    aud_ds.name = "flickr_soundnet"
    aud_spec = FeatureSpec.for_retrieval(cfg, "audio", layer_index=args.aud_layer)
    aud_feats = fs.get_audio_features(
        loader=DataLoader(aud_ds, batch_size=cfg["features"]["batch_size"], shuffle=False,
                          num_workers=cfg["features"]["num_workers"]),
        aud_model_name=cfg["features"]["aud_model_name"],
        suffix=aud_spec.cache_suffix("eval"), pool=aud_spec.pool, layer_index=aud_spec.layer_index,
    )
    aud_mask = fs.load_audio_mask(cfg["features"]["aud_model_name"], "flickr_soundnet",
                                  aud_spec.cache_suffix("eval"))
    print(f"[flickr] img{tuple(img_feats.shape)} aud{tuple(aud_feats.shape)} "
          f"aud_mask={'Y' if aud_mask is not None else 'N(all-valid)'}")

    # --- mixed anchor load: image=A_I0 (bl_raw), audio=audio anchors (3.x) ---
    img_ck = torch.load(args.img_ckpt, map_location="cpu", weights_only=False)
    aud_ck = torch.load(args.aud_ckpt, map_location="cpu", weights_only=False)
    ai = load_alignment_layer(img_ck["alignment_image"], "image", DEV).eval()   # A_I0, DINOv2
    aa = load_alignment_layer(aud_ck["alignment_image"], "image", DEV).eval()   # audio anchors
    ie = profiles(ai, img_feats)                 # (N, K)
    ae = profiles(aa, aud_feats, aud_mask)       # (N, K)

    a2i = instance_recall(ae, ie)                # query audio -> retrieve its image
    i2a = instance_recall(ie, ae)                # query image -> retrieve its audio
    n = len(df)
    print(f"\n[{args.label or 'cross_modal'}] Flickr-SoundNet  N={n}")
    print(f"{'dir':4} | {'R@1':>7} {'R@5':>7} {'R@10':>7}   (chance R@1/5/10 = "
          f"{100/n:.3f} / {500/n:.3f} / {1000/n:.3f} %)")
    print("-" * 44)
    for name, r in [("A2I", a2i), ("I2A", i2a)]:
        print(f"{name:4} | {100*r[1]:>7.2f} {100*r[5]:>7.2f} {100*r[10]:>7.2f}")


if __name__ == "__main__":
    main()
