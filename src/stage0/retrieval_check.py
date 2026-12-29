"""Stage 0b §15.1b-2 — official-protocol retrieval for the three checkpoints.

§3j reported bl_raw I->T R@1 = 16.0%, far below the ReLATE preprint's 53.2% avg for
the same encoder pair (DINOv2 ViT-L + Qwen2.5-0.5B). But §3j used a NON-standard
protocol: strict-diagonal recall over the caption-duplicated eval cache (one image
repeated 5x), AND it dropped the CLS token (img[:, 1:, :]). This script instead uses
the repo's OWN retrieval path (src/evaluation/retrieval.py), exactly as
AlignmentTrainer.evaluate_retrieval does with evaluation.drop_duplicates=False:

  * full 257 image tokens (CLS included) -- what training/retrieval use (§15.1b-4).
  * real alignment forward (PALAlignmentLayer -> ASP/CAP pooled, L2-normed profile).
  * I->T  : retrieval_metrics_df         -- image's 5 captions all count as correct.
  * T->I  : text_to_image_retrieval_metrics -- gallery dedup'd to unique images.

Reports R@1/5/10 both directions on COCO Karpathy test (5000 img / 25010 cap) and
Flickr30k test (1000 img / 5000 cap) for bl_raw, tf_whiten_cap, tf_whiten_fps.
The I->T/T->I/COCO/Flickr mean is the number comparable to the preprint's 53.2%.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.retrieval_check
"""

from __future__ import annotations

import argparse

import torch

from src.evaluation.retrieval import (
    retrieval_metrics_df,
    text_to_image_retrieval_metrics,
)
from src.stage0.ckpt_readout import CKPTS
from src.utils.checkpoint import load_alignment_layer

DEV = torch.device("cuda")
FEAT = "results/features"
DATASETS = {
    "coco": {
        "img": f"{FEAT}/vit_large_patch14_dinov2.lvd142m-coco_karpathy-eval-none_layer-23-r224.npy",
        "txt": f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23.npy",
        "mask": f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23_mask.npy",
    },
    "flickr": {
        "img": f"{FEAT}/vit_large_patch14_dinov2.lvd142m-Flickr30kDataset-eval-none_layer-23-r224.npy",
        "txt": f"{FEAT}/Qwen_Qwen2.5_0.5B-Flickr30kDataset-eval-none_layer-23.npy",
        "mask": f"{FEAT}/Qwen_Qwen2.5_0.5B-Flickr30kDataset-eval-none_layer-23_mask.npy",
    },
}


def load(path, key="features"):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return d[key] if isinstance(d, dict) and key in d else d


@torch.no_grad()
def pooled(layer, feats, mask=None, bs=256):
    """Real alignment forward over full tokens -> (N, K) L2-normed profile."""
    out = []
    for i in range(0, feats.shape[0], bs):
        z = feats[i : i + bs].float().to(DEV)
        m = None if mask is None else mask[i : i + bs].to(DEV)
        out.append(layer(z, m).cpu())
    return torch.cat(out, 0)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", default="bl_raw,tf_whiten_cap,tf_whiten_fps")
    p.add_argument("--datasets", default="coco,flickr")
    p.add_argument("--txt_ckpt", default=None,
                   help="Optional raw path: load the TEXT anchor layer from here instead "
                        "of each --ckpt (image anchors still from --ckpt). image<->text "
                        "FORGETTING probe: --ckpts bl_raw --txt_ckpt <3.3c> swaps A_T0->A_T "
                        "(both Qwen-23, 512x896); the R@1 drop vs plain bl_raw is the "
                        "forgetting caused by the cov-penalised text-anchor drift.")
    args = p.parse_args()
    txt_override = None
    if args.txt_ckpt:
        _tc = torch.load(args.txt_ckpt, map_location="cpu", weights_only=False)
        txt_override = load_alignment_layer(_tc["alignment_text"], "text", DEV).eval()
        print(f"[forgetting] text anchors OVERRIDDEN from {args.txt_ckpt} "
              f"(epoch={_tc.get('epoch')}) -- image anchors still per --ckpt\n")

    data = {}
    for name in args.datasets.split(","):
        d = DATASETS[name]
        img = load(d["img"])                 # (N, 257, 1024)
        tf = torch.load(d["txt"], map_location="cpu", weights_only=False, mmap=True)
        txt, df = tf["features"], tf["dataframe"]
        mask = load(d["mask"], "mask")
        N = min(img.shape[0], txt.shape[0])
        data[name] = dict(img=img[:N], txt=txt[:N], mask=mask[:N], df=df.iloc[:N].reset_index(drop=True))
        print(f"{name}: img{tuple(img.shape)} txt{tuple(txt.shape)} "
              f"uniq_img={data[name]['df']['image_path'].nunique()} rows={N}")

    print(f"\n{'ckpt':15s} {'dataset':8s} | "
          f"{'I2T R@1':>7} {'R@5':>5} {'R@10':>5} | {'T2I R@1':>7} {'R@5':>5} {'R@10':>5}")
    print("-" * 72)

    for cname in args.ckpts.split(","):
        c = torch.load(CKPTS[cname], map_location="cpu", weights_only=False)
        ai = load_alignment_layer(c["alignment_image"], "image", DEV).eval()
        at = txt_override if txt_override is not None else \
            load_alignment_layer(c["alignment_text"], "text", DEV).eval()
        label = cname if txt_override is None else f"{cname}+txtOvr"
        means = []
        for dname, d in data.items():
            ie = pooled(ai, d["img"])
            te = pooled(at, d["txt"], d["mask"])
            i2t = retrieval_metrics_df(ie, te, df=d["df"], image_column="image_path")
            t2i = text_to_image_retrieval_metrics(te, ie, df=d["df"], image_column="image_path")
            print(f"{label:15s} {dname:8s} | "
                  f"{100*i2t['R@1']:>7.1f} {100*i2t['R@5']:>5.1f} {100*i2t['R@10']:>5.1f} | "
                  f"{100*t2i['R@1']:>7.1f} {100*t2i['R@5']:>5.1f} {100*t2i['R@10']:>5.1f}")
            means += [i2t["R@1"], t2i["R@1"]]
        print(f"{label:15s} {'MEAN R@1 (vs preprint 53.2%)':31s} -> {100*sum(means)/len(means):.1f}%")
        print("-" * 72)


if __name__ == "__main__":
    main()
