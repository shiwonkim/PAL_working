"""Stage 0b §14.4 — image path (inject_image). Apply the TEXT-fit readout g to
IMAGE relative coords. The transform never saw an image (zero-shot stitching test).

Pipeline (per checkpoint):
  z_img = DINOv2 block23 patches (256, 1024)
  r_img = ψ_ckpt_img(z_img, A_img)          # (256, K)  image anchors
  pool r_img -> n regions (g16=16, g64=64, all=256, asp1=1)
  ẑ = g(r_region)  [§14.3 readout, text-fit] -> S' state ; inject at T=3
  generate; compare to the image's reference captions.

Conditions: none / mismatch(other image) / inject / text(caption) / text_readout
(that caption's text states through same g = image path's upper bound).

Train dev 50 for now (held-out karpathy test deferred to eval, §14.6).

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.image_inject --sp 12
"""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

from src.stage0.affine_bridge import collect_pairs, ridge_fit
from src.stage0.ckpt_readout import CKPTS, ckpt_r
from src.stage0.model_io import forward_capture, load_qwen_lm
from src.stage0.prompt_transfer import (
    DEVICE, _scale_vecs, build_prompt_ids, caption_nll, dev_captions,
    gate_c_norms, greedy_inject,
)
from src.stage0.sampling import (
    assert_disjoint_images, image_feats_257, karpathy_test_split, pooled_profile,
)
from src.stage0.rt_pool_eval import recall
from src.stage0.generate_eval import bleu4
from src.utils.checkpoint import load_alignment_layer
from src.evaluation.zero_shot_segmentation import build_vision_encoder, load_config
from PIL import Image

S_HI, T_INJ = 23, 3
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
VCFG = "configs/pal/vitl_roberta/token_k512.yaml"  # DINOv2 ViT-L vision cfg
NREGIONS = {"g16": 16, "g64": 64, "all": 256, "asp1": 1}


def pool_regions(r, n):
    """r (256, K) patch coords on 16x16 grid -> (n, K) region-mean. asp1 = global mean."""
    if n == 1:
        return r.mean(0, keepdim=True)
    if n == 256:
        return r
    side = int(round(n ** 0.5))         # 16->4x4=16, 64->8x8=64
    g = int(round(256 ** 0.5))          # 16
    bs = g // side
    rg = r.reshape(g, g, -1)
    out = []
    for i in range(side):
        for j in range(side):
            out.append(rg[i*bs:(i+1)*bs, j*bs:(j+1)*bs].reshape(-1, r.shape[1]).mean(0))
    return torch.stack(out)


@torch.no_grad()
def dino_patches(vision_model, image_transform, img_path, layer_img, device):
    pil = Image.open(img_path).convert("RGB")
    img_t = image_transform(pil).unsqueeze(0).float().to(device)
    out = vision_model(img_t)
    feats = out[list(out.keys())[layer_img]].squeeze(0)        # (T, D)
    n_prefix = int(getattr(vision_model, "num_prefix_tokens", 1))
    return feats[n_prefix:, :].float()                         # (256, D) patches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sp", type=int, default=12, choices=[12, 6])
    p.add_argument("--n_eval", type=int, default=50)
    p.add_argument("--n_train_caps", type=int, default=3000)
    p.add_argument("--regions", default="asp1,g16,g64")
    args = p.parse_args()
    Sp = args.sp

    model, tok = load_qwen_lm(DEVICE)

    # §15.1d-1: eval images come from the held-out Karpathy TEST split (image-unit,
    # dev/eval disjoint), NOT CocoCaptionDataset-train (which alignment trained on).
    split = karpathy_test_split(tok, n_dev=50, n_eval=200)
    dev = split["dev"]
    evalset = [(r["caption"], r["image_path"], r["refs"]) for r in dev]
    dev_ips = {r["image_path"] for r in dev}
    # §15.1d-1: cached 257-token (CLS + 256 patch) DINOv2 feats, training preprocessing.
    img257 = image_feats_257(dev)                              # (50, 257, 1024)
    patches = img257[:, 1:, :]                                 # (50, 256, 1024) regions

    # g is fit on TEXT (train split); §15.1d-3 assert its images are disjoint from dev.
    train_df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    train_first = train_df.groupby("image_path")["captions"].first()
    dev_caps = {r["caption"] for r in dev}
    train_caps = [c for c in train_first.tolist() if c not in dev_caps][: args.n_train_caps]
    assert_disjoint_images(set(train_first.index), dev, name="g-train(text)")

    _, _, table = gate_c_norms(model, tok, [r["caption"] for r in dev])
    m = {L: table[L]["mean_pos>=1"] for L in table}

    # text pairs for g fit (h23->S' ridge, used per ckpt via r)
    pairs = collect_pairs(model, tok, train_caps, [S_HI, Sp])
    Ntr = pairs[S_HI].shape[0]
    perm = torch.randperm(Ntr, generator=torch.Generator(device=DEVICE).manual_seed(0), device=DEVICE)
    tr, ho = perm[:int(0.9*Ntr)], perm[int(0.9*Ntr):]

    # mismatch partner: another eval image (always a different image)
    g2 = torch.Generator().manual_seed(1)
    partner = [(i+1+int(torch.randint(len(evalset)-1,(1,),generator=g2)))%len(evalset)
               for i in range(len(evalset))]
    print(f"S'={Sp} T={T_INJ} | TEST dev imgs={len(evalset)} regions={args.regions}")

    for name, path in CKPTS.items():
        c = torch.load(path, map_location="cpu", weights_only=False)
        at = load_alignment_layer(c["alignment_text"], "text", DEVICE).eval()
        ai = load_alignment_layer(c["alignment_image"], "image", DEVICE).eval()
        # §14.3 readout g: ckpt text r -> S' (fit on text, applied to image r)
        r_tr = ckpt_r(at, pairs[S_HI])
        best = (None, -1e9)
        for lam in [1e1, 1e2, 1e3, 1e4]:
            M, b = ridge_fit(r_tr[tr], pairs[Sp][tr], lam)
            pr = r_tr[ho] @ M + b
            r2 = (1-((pairs[Sp][ho]-pr)**2).sum()/((pairs[Sp][ho]-pairs[Sp][ho].mean(0))**2).sum()).item()
            if r2 > best[1]: best = (lam, r2); G, cc = M, b
        lam, r2 = best
        # precompute image r per eval image from cached patches (256, K)
        img_r = [ckpt_r(ai, patches[i].float().to(DEVICE)) for i in range(len(evalset))]
        # §15.1d-2: asp1 = the checkpoint's own ASP/CAP pooled profile over the FULL
        # 257 tokens (CLS incl), i.e. the official alignment forward (== §3jb retrieval
        # input, verified bit-exact). Region conds (g16/g64/all) stay patch-256.
        img_asp1 = pooled_profile(ai, img257, device=DEVICE)   # (50, K)

        print(f"\n[{name}] readout g R²(text)={r2:.3f}")
        print(f"  {'cond/region':16s} {'inject%':>7} {'none%':>6} {'mm→p%':>6} {'bleu4':>6}")
        for reg in args.regions.split(","):
            n = NREGIONS[reg]
            rbar_of = (lambda idx: img_asp1[idx:idx+1].to(DEVICE)) if reg == "asp1" \
                else (lambda idx: pool_regions(img_r[idx], n))
            nr=nn=mm=bl=0.0
            for i,(cap,ip,refs) in enumerate(evalset):
                pids, start = build_prompt_ids(tok, n)
                refwords = set().union(*[set(_rw(r)) for r in refs])
                # inject (this image's vectors)
                v = _scale_vecs(rbar_of(i) @ G + cc, "norm", m[T_INJ], m[Sp])
                gen = greedy_inject(model, tok, pids, start, T=T_INJ, inject=v, max_new=n+8)
                nr += _rec_union(gen, refwords)
                bl += max(bleu4(tok(" "+r,add_special_tokens=False)["input_ids"],
                                tok(" "+gen,add_special_tokens=False)["input_ids"]) for r in refs)
                # none (n empty slots, no replacement = floor)
                gen0 = greedy_inject(model, tok, pids, start, inject=None, max_new=n+8)
                nn += _rec_union(gen0, refwords)
                # mismatch (another image's vectors, same region scheme)
                vm = _scale_vecs(rbar_of(partner[i]) @ G + cc, "norm", m[T_INJ], m[Sp])
                gen_m = greedy_inject(model, tok, pids, start, T=T_INJ, inject=vm, max_new=n+8)
                pref = set().union(*[set(_rw(r)) for r in evalset[partner[i]][2]])
                mm += _rec_union(gen_m, pref)
            N=len(evalset)
            print(f"  {reg+'(n='+str(n)+')':16s} {100*nr/N:>7.1f} {100*nn/N:>6.1f} "
                  f"{100*mm/N:>6.1f} {bl/N:>6.3f}")

        # text_readout (region-independent CEILING for the image path): the image's
        # OWN caption's real text states h23 through the SAME g (= §14.3 text readout).
        tr_nr = 0.0
        for (cap, ip, refs) in evalset:
            ids = tok(cap, return_tensors="pt").to(DEVICE)["input_ids"]
            _, hs = forward_capture(model, ids, torch.ones_like(ids))
            h23 = hs[S_HI][0, 1:, :].float()
            ncap = ids.shape[1] - 1
            v = _scale_vecs(ckpt_r(at, h23) @ G + cc, "norm", m[T_INJ], m[Sp])
            pids, start = build_prompt_ids(tok, ncap)
            gen = greedy_inject(model, tok, pids, start, T=T_INJ, inject=v, max_new=ncap+8)
            refwords = set().union(*[set(_rw(rc)) for rc in refs])
            tr_nr += _rec_union(gen, refwords)
        print(f"  {'text_readout':16s} {100*tr_nr/len(evalset):>7.1f} {'—':>6} {'—':>6} {'—':>6}")


import re
_STOP = set("a an the and or of with in on at to for its it is are was were be this that these those by from as".split())
def _rw(t): return [w for w in re.findall(r"[a-z]+", t.lower()) if w not in _STOP and len(w)>2]
def _rec_union(gen, refwords):
    if not refwords: return float("nan")
    gw = set(_rw(gen)); return len(gw & refwords)/len(refwords)


if __name__ == "__main__":
    main()
