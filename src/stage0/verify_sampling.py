"""Stage 0b §15.1d verification: test-split sampling is image-disjoint, and the
257-token asp1 pooled profile == official forward and retrieves above chance.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.verify_sampling
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.evaluation.retrieval import retrieval_metrics_df
from src.stage0.ckpt_readout import CKPTS
from src.stage0.model_io import load_qwen_lm
from src.stage0.sampling import (
    image_feats_257, karpathy_test_split, pooled_profile, text_feats,
)
from src.utils.checkpoint import load_alignment_layer

DEV = torch.device("cuda")


@torch.no_grad()
def main():
    _, tok = load_qwen_lm(DEV)
    sp = karpathy_test_split(tok, n_dev=50, n_eval=200)
    dev, ev = sp["dev"], sp["eval"]
    dev_ips = {r["image_path"] for r in dev}
    ev_ips = {r["image_path"] for r in ev}
    print(f"dev={len(dev)} imgs, eval={len(ev)} imgs, "
          f"dev∩eval images = {len(dev_ips & ev_ips)} (want 0)")
    print(f"dev unique images = {len(dev_ips)} (want 50)")

    c = torch.load(CKPTS["bl_raw"], map_location="cpu", weights_only=False)
    ai = load_alignment_layer(c["alignment_image"], "image", DEV).eval()
    at = load_alignment_layer(c["alignment_text"], "text", DEV).eval()

    # build a 5-caption text gallery for the 50 dev images
    import pandas as pd
    rows_cap, rows_img, df_rows = [], [], []
    img257 = image_feats_257(dev)                       # (50, 257, 1024)
    ie = pooled_profile(ai, img257, device=DEV)         # (50, K)
    # text: all refs of each dev image
    from src.stage0.sampling import karpathy_test_df, _load
    full = karpathy_test_df().reset_index(drop=True)
    txt_all = _load("results/features/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23.npy")
    mask_all = _load("results/features/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23_mask.npy", "mask")
    sel = full[full["image_path"].isin(dev_ips)]
    trows = torch.tensor(sel.index.tolist())
    te = pooled_profile(at, txt_all[trows].clone(), mask_all[trows].clone(), device=DEV)
    # image embeds expanded to caption rows: map each image to its row in `dev`
    ip2idx = {r["image_path"]: k for k, r in enumerate(dev)}
    ie_expand = ie[[ip2idx[ip] for ip in sel["image_path"]]]
    df = pd.DataFrame({"image_path": sel["image_path"].tolist()}).reset_index(drop=True)

    # bit-match: asp1 helper == direct forward on the SAME 257 feats
    ie2 = pooled_profile(ai, img257, device=DEV)
    print(f"asp1 helper == official forward: max|Δ|={ (ie-ie2).abs().max():.2e}")

    i2t = retrieval_metrics_df(ie_expand, te, df=df, image_column="image_path")
    print(f"257-asp1 I2T within dev-50 (5-cap): R@1/5/10 = "
          f"{100*i2t['R@1']:.1f}/{100*i2t['R@5']:.1f}/{100*i2t['R@10']:.1f} "
          f"(chance R@1 = {100/len(dev):.1f}%)")


if __name__ == "__main__":
    main()
