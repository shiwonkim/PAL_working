"""Stage 0b §14.5 — image-coordinate diagnostics (NO generation).

§14.4 showed image inject ≈ mismatch (content 0) though text readout works. §14.7:
"transform works but image coords differ from text coords." This localizes WHY:

  1. distribution: per-dim mean/std, L2 norm of r_img (patch & g16-pooled) vs r_txt (token)
  2. nearest-sim: each image region r -> nearest cosine to a text-token r pool;
     compare to text-token-to-text-token nearest (is the image r even near the manifold?)
  3. token recall: for image regions, the top-5 nearest text tokens' strings
     (does a dog-region land near "dog"?) — 10 images, qualitative.

All on the checkpoint's own relative coords (ckpt_r). bl_raw first; others optional.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.image_diag
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from PIL import Image

from src.stage0.ckpt_readout import CKPTS, ckpt_r
from src.stage0.image_inject import dino_patches, pool_regions
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import DEVICE, dev_captions
from src.utils.checkpoint import load_alignment_layer
from src.evaluation.zero_shot_segmentation import build_vision_encoder, load_config

CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
VCFG = "configs/pal/vitl_roberta/token_k512.yaml"
S_HI = 23


@torch.no_grad()
def text_token_r(model, tok, at, caps, device=DEVICE):
    """Pool of text-token relative coords r_txt (M, K) + their token strings."""
    rs, toks = [], []
    for ci in range(0, len(caps), 64):
        enc = tok(caps[ci:ci+64], return_tensors="pt", padding=True).to(device)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        am = enc["attention_mask"].bool().clone(); am[:, 0] = False
        h = hs[S_HI].float()
        for b in range(h.shape[0]):
            v = int(enc["attention_mask"][b].sum())
            for pos in range(1, v):
                rs.append(ckpt_r(at, h[b, pos:pos+1]))
                toks.append(tok.convert_ids_to_tokens(int(enc["input_ids"][b, pos])))
    return torch.cat(rs, 0), toks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_eval", type=int, default=30)
    p.add_argument("--ckpts", default="bl_raw")
    args = p.parse_args()

    model, tok = load_qwen_lm(DEVICE)
    cfg = load_config(VCFG)
    vision_model, image_transform, _ = build_vision_encoder(cfg, DEVICE)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    first = df.groupby("image_path")["captions"].first()
    caps = dev_captions(tok, args.n_eval)
    img_of = {first[ip]: ip for ip in first.index}
    imgs = [(c, img_of[c]) for c in caps if c in img_of][:args.n_eval]
    txt_caps = first.tolist()[:800]  # text-token r pool source

    def stats(x):
        return x.norm(dim=-1).mean().item(), x.mean(0).abs().mean().item(), x.std(0).mean().item()

    for name in args.ckpts.split(","):
        c = torch.load(CKPTS[name], map_location="cpu", weights_only=False)
        at = load_alignment_layer(c["alignment_text"], "text", DEVICE).eval()
        ai = load_alignment_layer(c["alignment_image"], "image", DEVICE).eval()

        r_txt, txt_tok = text_token_r(model, tok, at, txt_caps)   # (M, K)
        # image patch r + g16
        patch_r, g16_r, cap_of_img = [], [], []
        for (cap, ip) in imgs:
            z = dino_patches(vision_model, image_transform, ip, 23, DEVICE)
            r = ckpt_r(ai, z)                                      # (256, K)
            patch_r.append(r); g16_r.append(pool_regions(r, 16)); cap_of_img.append(cap)
        patch_all = torch.cat(patch_r, 0); g16_all = torch.cat(g16_r, 0)

        print(f"\n===== [{name}] §14.5 diagnostics =====")
        for lbl, x in [("r_txt(token)", r_txt), ("r_img(patch)", patch_all), ("r_img(g16)", g16_all)]:
            nrm, mu, sd = stats(x)
            print(f"  {lbl:14s} L2={nrm:.3f}  |mean|={mu:.4f}  std={sd:.4f}")

        # nearest-sim: image region r -> nearest text-token r (cosine)
        rt = F.normalize(r_txt, dim=-1)
        def near(x, sample=2000):
            xn = F.normalize(x[:sample], dim=-1)
            sims = xn @ rt.T
            top = sims.max(1)
            return top.values.mean().item(), top.indices
        img_near, img_idx = near(g16_all)
        # text-text nearest (exclude self by taking 2nd)
        tn = F.normalize(r_txt[:2000], dim=-1)
        tt = (tn @ rt.T).topk(2, dim=1).values[:, 1].mean().item()
        print(f"  nearest-cos: r_img(g16)->r_txt = {img_near:.3f} | r_txt->r_txt = {tt:.3f}")

        # token recall: 10 g16 regions of first 2 images, top-5 nearest text tokens
        print("  --- image-region -> nearest text tokens (top5) ---")
        for ii in range(min(2, len(imgs))):
            print(f"  img '{imgs[ii][0][:50]}'")
            g = pool_regions(patch_r[ii], 16)
            gn = F.normalize(g, dim=-1); sims = gn @ rt.T
            for rgn in range(0, 16, 4):  # 4 of 16 regions
                t5 = sims[rgn].topk(5).indices.tolist()
                words = [txt_tok[j].replace("Ġ", "") for j in t5]
                print(f"    region {rgn:2d}: {words}")


if __name__ == "__main__":
    main()
