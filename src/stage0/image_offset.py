"""Stage 0b §15.2 — modality offset diagnosis + statistics-only correction.

§3i compared only L2/std and said "not a distribution shift". But a constant MEAN
offset (common in contrastive) is invisible to those. All-regions-collapse-to-
function-words is the classic look of an offset. Here: measure μ_img vs μ_txt, a
logistic probe (img-vs-txt separability), centered nearest-cos; then correct with
shift / shift_scale (stats only, no paired data) and re-check token recall +
inject vs mismatch.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.image_offset --ckpts bl_raw
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from src.stage0.ckpt_readout import CKPTS, ckpt_r
from src.stage0.image_inject import dino_patches, pool_regions
from src.stage0.image_diag import text_token_r
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import DEVICE, dev_captions
from src.utils.checkpoint import load_alignment_layer
from src.evaluation.zero_shot_segmentation import build_vision_encoder, load_config

CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
VCFG = "configs/pal/vitl_roberta/token_k512.yaml"


def logistic_probe(Xa, Xb, device=DEVICE, iters=300):
    """Separability of two point clouds: held-out accuracy of a linear probe."""
    X = torch.cat([Xa, Xb], 0)
    y = torch.cat([torch.zeros(len(Xa)), torch.ones(len(Xb))]).to(device)
    n = len(X); g = torch.Generator(device=device).manual_seed(0)
    perm = torch.randperm(n, generator=g, device=device)
    cut = int(0.8 * n); tr, te = perm[:cut], perm[cut:]
    w = torch.zeros(X.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        logit = X[tr] @ w + b
        loss = F.binary_cross_entropy_with_logits(logit, y[tr])
        loss.backward(); opt.step()
    with torch.no_grad():
        acc = (((X[te] @ w + b) > 0).float() == y[te]).float().mean().item()
    return acc


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", default="bl_raw")
    p.add_argument("--n_stat", type=int, default=2000)
    p.add_argument("--n_img", type=int, default=10)
    args = p.parse_args()

    model, tok = load_qwen_lm(DEVICE)
    cfg = load_config(VCFG)
    vision_model, image_transform, _ = build_vision_encoder(cfg, DEVICE)
    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    first = df.groupby("image_path")["captions"].first()
    all_caps = first.tolist()
    stat_caps = all_caps[: args.n_stat]
    stat_imgs = [first.index[i] for i in range(args.n_stat, args.n_stat + 2000)]  # disjoint
    demo_caps = dev_captions(tok, args.n_img)
    demo_imgs = [(c, first[first == c].index[0] if (first == c).any() else None) for c in demo_caps]
    img_of = {first[ip]: ip for ip in first.index}

    for name in args.ckpts.split(","):
        c = torch.load(CKPTS[name], map_location="cpu", weights_only=False)
        at = load_alignment_layer(c["alignment_text"], "text", DEVICE).eval()
        ai = load_alignment_layer(c["alignment_image"], "image", DEVICE).eval()

        # stat pools: text-token r (μ_txt), image-patch r (μ_img), disjoint from demo
        r_txt, txt_tok = text_token_r(model, tok, at, stat_caps)       # (M,K)
        r_img_list = []
        for ip in stat_imgs[:1000]:
            z = dino_patches(vision_model, image_transform, ip, 23, DEVICE)
            r_img_list.append(ckpt_r(ai, z))
        r_img = torch.cat(r_img_list, 0)                                # (P,K)
        mu_t, mu_i = r_txt.mean(0), r_img.mean(0)
        sd_t, sd_i = r_txt.std(0), r_img.std(0)

        print(f"\n===== [{name}] §15.2 offset diagnosis =====")
        print(f"  ‖μ_img−μ_txt‖={(mu_i-mu_t).norm():.4f}  cos(μ_img,μ_txt)={F.cosine_similarity(mu_i,mu_t,dim=0):.3f}")
        print(f"  mean dist to own μ: txt={ (r_txt-mu_t).norm(dim=-1).mean():.4f} img={(r_img-mu_i).norm(dim=-1).mean():.4f}")
        sub = min(3000, len(r_txt), len(r_img))
        probe = logistic_probe(r_txt[:sub], r_img[:sub])
        print(f"  logistic probe (img vs txt) acc = {probe:.3f}  (0.5=no offset, 1.0=separable)")
        # centered nearest-cos
        rt_c = F.normalize(r_txt - mu_t, dim=-1)
        ri_c = F.normalize((r_img[:2000] - mu_i), dim=-1)
        near_raw = (F.normalize(r_img[:2000],dim=-1) @ F.normalize(r_txt,dim=-1).T).max(1).values.mean().item()
        near_cen = (ri_c @ rt_c.T).max(1).values.mean().item()
        print(f"  nearest-cos img→txt: raw={near_raw:.3f}  centered={near_cen:.3f}")

        # correction + token recall on demo images
        rt_norm = F.normalize(r_txt, dim=-1)
        rt_cen_norm = rt_c
        print(f"  --- token recall after shift (demo imgs) ---")
        for cap, ip in demo_imgs[:3]:
            if ip is None: continue
            z = dino_patches(vision_model, image_transform, img_of.get(cap, ip), 23, DEVICE)
            g16 = pool_regions(ckpt_r(ai, z), 16)
            shift = g16 - mu_i + mu_t                          # shift correction
            for lbl, q, pool_ref in [("raw", F.normalize(g16,dim=-1), rt_norm),
                                      ("shift", F.normalize(shift,dim=-1), rt_norm),
                                      ("shift+center", F.normalize(g16-mu_i,dim=-1), rt_cen_norm)]:
                sims = q @ pool_ref.T
                # region 0 and 8 top-5
                w0 = [txt_tok[j].replace("Ġ","") for j in sims[0].topk(5).indices.tolist()]
                w8 = [txt_tok[j].replace("Ġ","") for j in sims[8].topk(5).indices.tolist()]
                print(f"    [{cap[:38]}] {lbl:12s} r0={w0} r8={w8}")


if __name__ == "__main__":
    main()
