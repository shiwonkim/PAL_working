"""Stage 1 §3.1b — aud_sep + text bridge (no training), the §4.3 baseline to beat.

3.1 (aud_sep) learns its OWN text anchors, so its coordinate system r_sep is unrelated
to bl_raw's r_0 (the no-bridge sanity is ~chance). §3.1b fits a TEXT-ONLY linear ridge
map W: r_sep(c) -> r_0(c) on shared captions, applies it to 3.1's AUDIO profiles to bring
them into bl_raw's space, then does audio<->image retrieval against bl_raw image profiles.

Captions: COCO train + WavCaps train (spec says AudioCaps; WavCaps substitutes as the
audio-domain text — we already have it and it keeps 3.1b un-handicapped). alpha is picked
on a held-out 2k by reconstruction MSE.

If 3.2 (shared anchors) > 3.1b -> sharing creates correspondence beyond a text bridge
(paper's core claim). 3.2 ~= 3.1b -> text bridge suffices.

Run: CUDA_VISIBLE_DEVICES=1 python -m src.stage1.text_bridge_31b \
        --img_ckpt <bl_raw> --sep_ckpt results/stage1_ckpts/aud_sep_epoch113.pth
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from src.utils.checkpoint import load_alignment_layer

DEV = torch.device("cuda")
F_ = "results/features"
N_EACH = 10_000      # captions sampled per source
N_HELDOUT = 2_000    # for alpha selection
SEED = 42
ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]


def load(path, key="features"):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return d[key] if isinstance(d, dict) and key in d else d


@torch.no_grad()
def pool(layer, feats, mask, idx=None, bs=256):
    """Pool token features through a text alignment layer -> (N, K) L2-normed profiles.
    If idx given, gather those (sorted) rows first (scattered mmap reads)."""
    if idx is not None:
        feats = feats[idx]
        mask = mask[idx] if mask is not None else None
    out = []
    for i in range(0, feats.shape[0], bs):
        z = feats[i : i + bs].float().to(DEV)
        m = None if mask is None else mask[i : i + bs].to(DEV)
        out.append(layer(z, m).cpu())
    return torch.cat(out, 0)


@torch.no_grad()
def instance_recall(q, g, ks=(1, 5, 10)):
    n = q.shape[0]
    sim = q.to(DEV) @ g.to(DEV).T
    order = sim.argsort(dim=1, descending=True)
    ranks = (order == torch.arange(n, device=DEV).unsqueeze(1)).float().argmax(dim=1)
    return {k: round(100 * (ranks < k).float().mean().item(), 2) for k in ks}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img_ckpt", required=True, help="bl_raw (image anchors A_I0 + text A_T0)")
    p.add_argument("--sep_ckpt", required=True, help="3.1 aud_sep (audio anchors + text A_T)")
    args = p.parse_args()

    img_ck = torch.load(args.img_ckpt, map_location="cpu", weights_only=False)
    sep_ck = torch.load(args.sep_ckpt, map_location="cpu", weights_only=False)
    at_0 = load_alignment_layer(img_ck["alignment_text"], "text", DEV).eval()    # bl_raw text A_T0
    at_sep = load_alignment_layer(sep_ck["alignment_text"], "text", DEV).eval()  # 3.1 text A_T
    ai_0 = load_alignment_layer(img_ck["alignment_image"], "image", DEV).eval()  # bl_raw image A_I0
    ai_sep = load_alignment_layer(sep_ck["alignment_image"], "image", DEV).eval()  # 3.1 audio

    # --- caption profiles r_sep(c) & r_0(c) from the SAME Qwen-L23 tokens ---
    g = torch.Generator().manual_seed(SEED)
    rsep, r0 = [], []
    for name, tag in [("COCO", "CocoCaptionDataset"), ("WavCaps", "WavCapsDataset")]:
        tok = load(f"{F_}/Qwen_Qwen2.5_0.5B-{tag}-train-none_layer-23.npy")
        msk = load(f"{F_}/Qwen_Qwen2.5_0.5B-{tag}-train-none_layer-23_mask.npy", "mask")
        idx = torch.randperm(tok.shape[0], generator=g)[:N_EACH].sort().values
        rsep.append(pool(at_sep, tok, msk, idx))
        r0.append(pool(at_0, tok, msk, idx))
        print(f"  {name}: sampled {len(idx)} / {tok.shape[0]} captions")
    X = torch.cat(rsep).double()   # (2N, K)  3.1 coords
    Y = torch.cat(r0).double()     # (2N, K)  bl_raw coords
    perm = torch.randperm(X.shape[0], generator=g)
    ho, tr = perm[:N_HELDOUT], perm[N_HELDOUT:]
    Xtr, Ytr, Xho, Yho = X[tr], Y[tr], X[ho], Y[ho]

    # --- ridge W: r_sep -> r_0, alpha by held-out reconstruction MSE ---
    XtX = Xtr.T @ Xtr
    XtY = Xtr.T @ Ytr
    I = torch.eye(X.shape[1]).double()
    best = None
    for a in ALPHAS:
        W = torch.linalg.solve(XtX + a * I, XtY)        # (K, K)
        mse = ((Xho @ W - Yho) ** 2).sum(1).mean().item()
        print(f"  alpha={a:>8g}  heldout MSE={mse:.5f}")
        if best is None or mse < best[1]:
            best = (a, mse, W)
    alpha, mse, W = best
    print(f"  -> alpha*={alpha:g} (heldout MSE={mse:.5f}), W {tuple(W.shape)}")
    W = W.float().to(DEV)

    # --- Flickr-SoundNet: 3.1 audio profiles -> bridge -> compare w/ bl_raw images ---
    img = load(f"{F_}/vit_large_patch14_dinov2.lvd142m-flickr_soundnet-eval-none_layer-23-r224.npy")
    aud = load(f"{F_}/BEATs_iter3-flickr_soundnet-eval-none_layer-12-c10.npy")
    amask = load(f"{F_}/BEATs_iter3-flickr_soundnet-eval-none_layer-12-c10_mask.npy", "mask")
    ie = pool(ai_0, img, None)                               # bl_raw image profiles (N, K)
    ae_sep = pool(ai_sep, aud, amask)                        # 3.1 audio profiles (3.1 space)
    ae_bridged = F.normalize(ae_sep.to(DEV) @ W, dim=-1).cpu()   # -> bl_raw space, renorm
    n = ie.shape[0]
    print(f"\n[3.1b text-bridge]  Flickr-SoundNet N={n}  (chance R@1={100/n:.3f}%)")
    print(f"{'dir':4} | {'R@1':>7} {'R@5':>7} {'R@10':>7}")
    print("-" * 36)
    print(f"{'A2I':4} | " + " ".join(f"{instance_recall(ae_bridged, ie)[k]:>7.2f}" for k in (1, 5, 10)))
    print(f"{'I2A':4} | " + " ".join(f"{instance_recall(ie, ae_bridged)[k]:>7.2f}" for k in (1, 5, 10)))


if __name__ == "__main__":
    main()
