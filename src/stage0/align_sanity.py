"""Stage 0b §15.1 — alignment-reproduction gate (align_sanity).

Before trusting §3h/§3i (image inject fails), verify the image pipeline reproduces
the checkpoint's own alignment. Two checks, must pass to proceed:

  Path A : checkpoint's pooled profile via PALAlignmentLayer.forward (the real
           alignment forward) on karpathy-eval cached features.
  Path B : our building blocks — ckpt_r (per-token/patch relative coords used by
           image_inject/ckpt_readout) then ASP-pool — must MATCH path A bit-wise.
  Retrieval: pooled r_img <-> pooled r_txt I->T / T->I R@1/5/10 must beat chance.

If A≠B or retrieval ~ chance, §3h/§3i are pipeline artifacts, not findings.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.align_sanity
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from src.stage0.ckpt_readout import CKPTS, ckpt_r
from src.utils.checkpoint import load_alignment_layer

FEAT = "results/features"
# karpathy-eval cached token features (image patches r224 / text layer23)
IMG = f"{FEAT}/vit_large_patch14_dinov2.lvd142m-coco_karpathy-eval-none_layer-23-r224.npy"
TXT = f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23.npy"
TXT_MASK = f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23_mask.npy"
DEV = torch.device("cuda")


def load_feat(path, key="features"):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return d[key] if isinstance(d, dict) and key in d else d


def asp_pool(sim, mask=None, tau=0.03):
    """CAP/ASP: softmax over tokens of sim/tau, weighted sum -> (B, K), L2-norm.
    Mirrors PALAlignmentLayer token forward (cosine path)."""
    logits = sim / tau
    if mask is not None:
        logits = logits.masked_fill(~mask.bool().unsqueeze(-1), float("-inf"))
    attn = F.softmax(logits, dim=1).nan_to_num(0.0)
    prof = (attn * sim).sum(1)
    return F.normalize(prof, dim=-1)


@torch.no_grad()
def pooled_pathA(layer, feats, mask=None, bs=256):
    """Real alignment forward: PALAlignmentLayer.forward over full tokens -> (N,K)."""
    out = []
    N = feats.shape[0]
    for i in range(0, N, bs):
        z = feats[i:i+bs].float().to(DEV)
        m = None if mask is None else mask[i:i+bs].to(DEV)
        out.append(layer(z, m).cpu())
    return torch.cat(out, 0)


@torch.no_grad()
def pooled_pathB(layer, feats, mask=None, bs=256):
    """Our blocks: ckpt_r per token (feature_transform+cosine) then asp_pool."""
    tau = float(getattr(layer, "pool_temperature", 0.03))
    out = []
    N = feats.shape[0]
    for i in range(0, N, bs):
        z = feats[i:i+bs].float().to(DEV)
        B, T, D = z.shape
        r = ckpt_r(layer, z.reshape(B*T, D)).reshape(B, T, -1)  # (B,T,K)
        m = None if mask is None else mask[i:i+bs].to(DEV)
        out.append(asp_pool(r, m, tau).cpu())
    return torch.cat(out, 0)


def recall_at(sim, ks=(1, 5, 10)):
    """sim (Nq, Nd), diagonal = positive. -> {k: R@k}."""
    n = sim.shape[0]
    rank = sim.argsort(dim=1, descending=True)
    gt = torch.arange(n).unsqueeze(1)
    pos = (rank == gt).float().argmax(1)  # rank index of the positive
    return {k: (pos < k).float().mean().item() for k in ks}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--ckpts", default="bl_raw,tf_whiten_cap,tf_whiten_fps")
    args = p.parse_args()

    img = load_feat(IMG)                       # (N, 257, 1024)
    txt = load_feat(TXT)
    tmask = load_feat(TXT_MASK, "mask")
    N = min(args.n, img.shape[0], txt.shape[0])
    img, txt, tmask = img[:N], txt[:N], tmask[:N]
    # image patches: drop CLS (num_prefix=1) to match image_inject
    img_patch = img[:, 1:, :]
    print(f"karpathy-eval: img{tuple(img.shape)} (patch {tuple(img_patch.shape)}) txt{tuple(txt.shape)} N={N}")

    for name in args.ckpts.split(","):
        c = torch.load(CKPTS[name], map_location="cpu", weights_only=False)
        ai = load_alignment_layer(c["alignment_image"], "image", DEV).eval()
        at = load_alignment_layer(c["alignment_text"], "text", DEV).eval()

        # Path A vs B on image (patch) and text
        A_img = pooled_pathA(ai, img_patch)
        B_img = pooled_pathB(ai, img_patch)
        A_txt = pooled_pathA(at, txt, tmask)
        B_txt = pooled_pathB(at, txt, tmask)
        di = (A_img - B_img).abs().max().item()
        dt = (A_txt - B_txt).abs().max().item()
        ci = F.cosine_similarity(A_img, B_img, dim=-1).mean().item()
        ct = F.cosine_similarity(A_txt, B_txt, dim=-1).mean().item()

        # retrieval with path A pooled
        sim = A_img @ A_txt.T  # (N, N) image->text
        i2t = recall_at(sim)
        t2i = recall_at(sim.T)
        print(f"\n[{name}]")
        print(f"  A≡B  image: max|Δ|={di:.2e} cos={ci:.5f} | text: max|Δ|={dt:.2e} cos={ct:.5f}")
        print(f"  retrieval (N={N}, chance R@1={100/N:.2f}%): "
              f"I2T R@1/5/10={100*i2t[1]:.1f}/{100*i2t[5]:.1f}/{100*i2t[10]:.1f}  "
              f"T2I={100*t2i[1]:.1f}/{100*t2i[5]:.1f}/{100*t2i[10]:.1f}")
        gate = "PASS" if (di < 1e-3 and dt < 1e-3 and i2t[1] > 0.05) else "FAIL"
        print(f"  GATE: {gate}")


if __name__ == "__main__":
    main()
