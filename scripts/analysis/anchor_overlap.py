"""Anchor overlap (hard/soft Dice) for PAL K=512 token-level ASP, cross-modal.

Spec: anchor_overlap_metrics.md. Measures how much the image-side and text-side PAL
profiles of the SAME sample share their top-k anchor support (matched), vs random
non-matching partners (mismatched, num_negatives=5, seed=42). Reports hard Dice and
soft Dice over k in {5,10,20,50}, chance = k/K, with the pitfall-1 guard (>=k strictly
positive entries per row). 3 seeds x {Flickr30k, COCO} retrieval test caption-level caches.
"""
from __future__ import annotations
import csv, glob, statistics as st
import torch
import torch.nn.functional as F
import sys
sys.path.insert(0, "/workspace/PAL")
from src.utils.checkpoint import load_alignment_layer

DEV = torch.device("cuda")
FEAT = "/workspace/PAL/results/features"
K = 512
KS = [1, 5, 10, 20, 50]
NEG = 5
SEED = 42

CKPT = {
    42: "migrated/results/alignment-sentence_transformers_all_roberta_large_v1-vit_large_patch14_dinov2.lvd142m-polished-firefly-177/(23, 24)_nan/checkpoints/checkpoint-epoch373.pth",
    44: "results/alignment-sentence_transformers_all_roberta_large_v1-vit_large_patch14_dinov2.lvd142m-token_k512_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epoch378.pth",
    123: "results/alignment-sentence_transformers_all_roberta_large_v1-vit_large_patch14_dinov2.lvd142m-token_k512_seed123/(23, 24)_nan_seed123/checkpoints/checkpoint-epoch311.pth",
}
DS = {  # dataset -> (image none cache, text none cache, text mask cache)
    "Flickr30k": ("vit_large_patch14_dinov2.lvd142m-Flickr30kDataset-eval-none_layer-23-r224.npy",
                   "sentence_transformers_all_roberta_large_v1-Flickr30kDataset-eval-none_layer-24.npy",
                   "sentence_transformers_all_roberta_large_v1-Flickr30kDataset-eval-none_layer-24_mask.npy"),
    "COCO":      ("vit_large_patch14_dinov2.lvd142m-coco_karpathy-eval-none_layer-23-r224.npy",
                   "sentence_transformers_all_roberta_large_v1-coco_karpathy-eval-none_layer-24.npy",
                   "sentence_transformers_all_roberta_large_v1-coco_karpathy-eval-none_layer-24_mask.npy"),
}


# ---- reference metric impl (anchor_overlap_metrics.md §6) ----
def topk_mask(P, k):
    idx = P.topk(k, dim=-1).indices
    return torch.zeros_like(P, dtype=torch.bool).scatter_(-1, idx, True)

def prep_soft(P, k, clamp=True, l1=True):
    Q = torch.where(topk_mask(P, k), P, torch.zeros_like(P))
    if clamp:
        Q = Q.clamp(min=0)
    if l1:
        s = Q.sum(-1, keepdim=True)
        Q = torch.where(s > 0, Q / s.clamp(min=torch.finfo(Q.dtype).tiny), Q)
    return Q

def hard_overlap(A, B, k):
    MA, MB = topk_mask(A, k), topk_mask(B, k)
    inter = (MA & MB).sum(-1).float()
    na, nb = MA.sum(-1).float(), MB.sum(-1).float()
    return 2 * inter / (na + nb), inter / (na + nb - inter)

def soft_overlap(A, B, k, **prep):
    a, b = prep_soft(A, k, **prep), prep_soft(B, k, **prep)
    smin = torch.minimum(a, b).sum(-1); smax = torch.maximum(a, b).sum(-1)
    tot = a.sum(-1) + b.sum(-1); nan = float("nan")
    dice = torch.where(tot > 0, 2 * smin / tot, torch.full_like(tot, nan))
    jacc = torch.where(smax > 0, smin / smax, torch.full_like(smax, nan))
    return dice, jacc


def load_cache(name, key):
    t = torch.load(f"{FEAT}/{name}", map_location="cpu", weights_only=False, mmap=True)
    return t[key]

@torch.no_grad()
def profiles(align, feats, mask=None, bs=128):
    """Apply alignment layer over (N,T,D) token features -> (N,K) L2-normed profiles."""
    out = []
    N = feats.shape[0]
    for i in range(0, N, bs):
        x = feats[i:i+bs].to(DEV).float()
        if mask is not None:
            m = mask[i:i+bs].to(DEV)
            p = align(x, m)
        else:
            p = align(x)
        out.append(p.cpu())
    return torch.cat(out)

def valid_rows(A, B, k):
    """pitfall-1 guard: both rows need >=k strictly positive entries."""
    return ((A > 0).sum(-1) >= k) & ((B > 0).sum(-1) >= k)

def mean_nan(x):
    x = x[~torch.isnan(x)]
    return x.mean().item() if len(x) else float("nan")


def run():
    rows = []  # (seed, dataset, k, metric, matched, mismatched, gap, chance, ndropped, N)
    for seed, ck in CKPT.items():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        ai = load_alignment_layer(c["alignment_image"], "image", DEV).eval()
        at = load_alignment_layer(c["alignment_text"], "text", DEV).eval()
        for dname, (imf, txf, mkf) in DS.items():
            img = load_cache(imf, "features"); txt = load_cache(txf, "features"); mask = load_cache(mkf, "mask")
            N = min(img.shape[0], txt.shape[0], mask.shape[0])
            print(f"[seed{seed} {dname}] img{tuple(img.shape)} txt{tuple(txt.shape)} mask{tuple(mask.shape)} -> N={N}")
            IP = profiles(ai, img[:N])
            TP = profiles(at, txt[:N], mask[:N])
            g = torch.Generator().manual_seed(SEED)
            # 5 mismatched permutations, j != i
            perms = []
            for _ in range(NEG):
                p = torch.randperm(N, generator=g)
                same = (p == torch.arange(N))
                if same.any():  # resolve fixed points by rolling them
                    p[same] = p[same].roll(1)
                perms.append(p)
            for k in KS:
                vr = valid_rows(IP, TP, k)
                ndrop = int((~vr).sum())
                hd, hj = hard_overlap(IP, TP, k)
                sd, sj = soft_overlap(IP, TP, k)
                matched = {"hard_dice": mean_nan(hd[vr]), "hard_jaccard": mean_nan(hj[vr]),
                           "soft_dice": mean_nan(sd[vr]), "soft_jaccard": mean_nan(sj[vr])}
                mm = {m: [] for m in matched}
                for p in perms:
                    vrp = valid_rows(IP, TP[p], k)
                    hdp, hjp = hard_overlap(IP, TP[p], k)
                    sdp, sjp = soft_overlap(IP, TP[p], k)
                    mm["hard_dice"].append(mean_nan(hdp[vrp])); mm["hard_jaccard"].append(mean_nan(hjp[vrp]))
                    mm["soft_dice"].append(mean_nan(sdp[vrp])); mm["soft_jaccard"].append(mean_nan(sjp[vrp]))
                chance = k / K
                chance_j = chance / (2 - chance)  # approx (Jensen); hard only
                for metric in ["hard_dice", "hard_jaccard", "soft_dice", "soft_jaccard"]:
                    mt = matched[metric]; mi = sum(mm[metric]) / len(mm[metric])
                    ch = chance if metric.endswith("dice") else chance_j
                    rows.append((seed, dname, k, metric, mt, mi, mt - mi, ch, ndrop, N))
    return rows


def aggregate(rows):
    # mean/std over seeds per (dataset,k,metric)
    agg = {}
    for seed, d, k, m, mt, mm, gap, ch, nd, N in rows:
        agg.setdefault((d, k, m), {"mt": [], "mm": [], "gap": [], "ch": ch})
        agg[(d, k, m)]["mt"].append(mt); agg[(d, k, m)]["mm"].append(mm); agg[(d, k, m)]["gap"].append(gap)
    return agg


if __name__ == "__main__":
    rows = run()
    # raw per-seed CSV
    with open("/workspace/PAL/scratchpad/anchor_overlap_raw.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed","dataset","k","metric","matched","mismatched","gap","chance","ndropped","N"])
        for r in rows: w.writerow([r[0],r[1],r[2],r[3],f"{r[4]:.4f}",f"{r[5]:.4f}",f"{r[6]:.4f}",f"{r[7]:.4f}",r[8],r[9]])
    agg = aggregate(rows)
    print("\n==== PAL K=512 token-level ASP — cross-modal anchor overlap (3-seed mean±std) ====")
    print(f"{'dataset':9}{'k':>4}{'metric':11}{'matched':>16}{'mismatched':>16}{'gap':>16}{'chance':>9}")
    out = [["dataset","k","metric","matched_mean","matched_std","mismatched_mean","mismatched_std","gap_mean","gap_std","chance"]]
    for (d,k,m),v in sorted(agg.items(), key=lambda x:(x[0][0],x[0][1],x[0][2])):
        mm_mean=st.mean(v["mt"]); mm_std=st.stdev(v["mt"]) if len(v["mt"])>1 else 0
        mi_mean=st.mean(v["mm"]); mi_std=st.stdev(v["mm"]) if len(v["mm"])>1 else 0
        g_mean=st.mean(v["gap"]); g_std=st.stdev(v["gap"]) if len(v["gap"])>1 else 0
        print(f"{d:9}{k:>4} {m:10}{mm_mean:8.4f}±{mm_std:.4f}{mi_mean:9.4f}±{mi_std:.4f}{g_mean:9.4f}±{g_std:.4f}{v['ch']:9.4f}")
        out.append([d,k,m,f"{mm_mean:.4f}",f"{mm_std:.4f}",f"{mi_mean:.4f}",f"{mi_std:.4f}",f"{g_mean:.4f}",f"{g_std:.4f}",f"{v['ch']:.4f}"])
    with open("/workspace/PAL/scratchpad/anchor_overlap_agg.csv","w",newline="") as f:
        csv.writer(f).writerows(out)
    print("\nwrote scratchpad/anchor_overlap_raw.csv + anchor_overlap_agg.csv")
