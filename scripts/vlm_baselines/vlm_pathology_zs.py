"""Frozen-VLM zero-shot classification on every pathology benchmark in the paper.

Generalises `vlm_official.py` (CRC100K + SICAP, synonym prompts only) so the
pathology table can be filled for all five benchmarks AND both prompt settings:

  --modes syn    : per-class synonyms x 22 histopathology templates (CONCH's protocol)
  --modes nosyn  : the single class name   x 22 templates

Prompts/classes/synonyms come from `src/evaluation/zero_shot_metadata.py` -- the
same source `src/eval.py` feeds PAL, so the rows are directly comparable (PAL is
run with `--zs <dataset>` and `evaluation.use_synonyms: {true,false}`). Nothing
is read from outside the repo.

Models: CONCH / QuiltNet / PLIP / CLIP, in the `vlm_eval` env (NOT `structure` --
open_clip pulls timm>=1.0, which breaks the PAL pipeline's torch.fx extractor).
MUSK pins torch 2.0.1 / timm 0.9.8 and so cannot share a process; it has its own
env and its own runner, `musk_zs.py`, which takes the same --datasets/--modes.

Usage:
  # the paper's rows: every model, every benchmark, both prompt settings
  CUDA_VISIBLE_DEVICES=1 python scripts/vlm_baselines/vlm_pathology_zs.py \
      --datasets crc100k sicap lc25000_lung lc25000_colon lc25000

  # one cell, and a forced CONCH resolution (to reproduce the A/B below)
  CUDA_VISIBLE_DEVICES=1 python scripts/vlm_baselines/vlm_pathology_zs.py \
      --models CONCH --datasets lc25000 --modes syn --conch-image-size 224
"""
import argparse
import os
import sys

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# scripts/vlm_baselines/<this file> -> repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from src.evaluation.zero_shot_metadata import (  # noqa: E402
    DATASETS_TO_CLASSES, DATASETS_TO_SYNONYMS, DATASETS_TO_TEMPLATES,
)

dev = "cuda"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Repo-relative by default: `data/` is the symlink into the dataset root (see
# CLAUDE.md / docs/data_setup.md). Override with PAL_DATA_ROOT=/abs/path.
DATA = os.environ.get("PAL_DATA_ROOT", os.path.join(_REPO, "data"))
# ImageFolder roots. The folder codes sort alphabetically into the same order as
# DATASETS_TO_CLASSES[<name>] (verified per dataset); keep that invariant when
# adding one. See docs/data_setup.md for the expected layout.
ROOTS = {
    "crc100k":       f"{DATA}/crc100k/CRC-VAL-HE-7K",
    "sicap":         f"{DATA}/sicap/eval",
    "lc25000_lung":  f"{DATA}/lc25000/lung",
    "lc25000_colon": f"{DATA}/lc25000/colon",
    # combined 5-way task: directory symlinks into the two per-organ trees
    "lc25000":       f"{DATA}/lc25000/all5",
}

# Input resolution is a NATIVE property of each checkpoint, not an experimental
# knob -- feeding a model the wrong resolution does not make the comparison
# fairer, it just degrades that model. CONCH is the one model here with no
# single native value: conch_ViT-B-16.json declares image_size 448, while
# CONCH's own CRC100K reproduction notebook sets force_image_size = 224. We
# therefore evaluated BOTH on every benchmark and report the better one per
# benchmark, which favours the baseline. Measured balanced accuracy, 448 -> 224:
#   crc100k        nosyn 0.606 -> 0.697    syn 0.756 -> 0.791     224 wins
#   sicap          nosyn 0.307 -> 0.350    syn 0.495 -> 0.515     224 wins
#   lc25000_lung   nosyn 0.948 -> 0.877    syn 0.969 -> 0.921     448 wins
#   lc25000_colon  nosyn 0.996 -> 0.973    syn 0.990 -> 0.987     448 wins
#   lc25000 5-way  nosyn 0.929 -> 0.886    syn 0.948 -> 0.919     448 wins
# 224/syn on crc100k reproduces CONCH's published 0.791 exactly. The direction
# REVERSES on LC25000, so there is no single best resolution; 224 wins on two of
# the three independent benchmarks (the lc25000 lung / colon / 5-way cells are
# the same 768px images relabelled, so they are ONE evidence point, not three).
# The obvious alternative mechanism -- effective magnification, i.e. apparent
# cell size after resizing -- does not survive either: SICAP's 512px tiles would
# sit closer to their native scale at 448, yet 224 wins there, and LC25000
# publishes no um/px at all. Treat the per-benchmark choice as empirical and
# disclose it as such; if a single value has to be named, 224 (CONCH's own
# notebook setting) is the better default.
#
# Asymmetry to disclose: CONCH gets two resolutions, the trained alignment
# layers get one (224, fixed by the UNI r224 feature cache). That favours the
# baseline.
CONCH_RES = {"crc100k": 224, "sicap": 224,
             "lc25000_lung": 448, "lc25000_colon": 448, "lc25000": 448}


def prompts_for(name, mode):
    """[[prompt, ...] per class] -- synonyms x templates, or class name x templates."""
    tmpl = DATASETS_TO_TEMPLATES[name]
    if mode == "syn":
        groups = DATASETS_TO_SYNONYMS[name]
    else:
        groups = [[c] for c in DATASETS_TO_CLASSES[name]]
    return [[t.format(s) for s in grp for t in tmpl] for grp in groups]


@torch.no_grad()
def build_protos(per_class, enc_txt):
    """Prototype = renormalised mean of the L2-normalised (synonym x template) embeddings."""
    W = []
    for pl in per_class:
        e = enc_txt(pl)
        e = e / e.norm(dim=-1, keepdim=True)
        p = e.mean(0)
        W.append(p / p.norm())
    return torch.stack(W, 1).to(dev)                      # (D, C)


@torch.no_grad()
def embed_images(ds, enc_img, bs):
    """Encode every image ONCE per dataset, L2-normalised, held on the CPU.

    A prompt setting only changes the classifier columns, never the image side,
    so `nosyn` and `syn` share one image pass: logits = E @ P.
    """
    E, Y = [], []
    for imgs, y in DataLoader(ds, batch_size=bs, num_workers=8):
        ie = enc_img(imgs)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        E.append(ie.float().cpu())
        Y.append(np.asarray(y))
    return torch.cat(E), np.concatenate(Y)


def score(E, y, protos):
    """balanced accuracy + weighted F1 (+ quadratic-weighted Cohen's kappa).

    bacc and weighted F1 are the pair CONCH reports (PLIP reports weighted F1
    alone). Quadratic kappa is CONCH's SICAP metric and is only meaningful where
    the label index order IS the grade order -- true for SICAP (0 benign, 1 G3,
    2 G4, 3 G5) and meaningless on the nominal benchmarks, where it is still
    printed but must not be reported.
    """
    p = (E.to(dev) @ protos).argmax(1).cpu().numpy()
    return (accuracy_score(y, p), balanced_accuracy_score(y, p),
            f1_score(y, p, average="weighted"),
            cohen_kappa_score(y, p, weights="quadratic"), len(y))


def run_model(tag, pp, enc_img, enc_txt, datasets, modes, bs, note=""):
    for name in datasets:
        ds = ImageFolder(ROOTS[name], transform=pp)
        E, y = embed_images(ds, enc_img, bs)
        for mode in modes:
            protos = build_protos(prompts_for(name, mode), enc_txt)
            mic, mac, f1w, kq, n = score(E, y, protos)
            print(f"{tag:9s} {name:14s} [{mode:5s}]: micro={mic:.3f}  "
                  f"macro={mac:.3f}  f1w={f1w:.3f}  kq={kq:.3f}  (n={n}){note}",
                  flush=True)


def conch_resolution_groups(datasets, requested):
    """[(image_size, [dataset, ...]), ...] -- one group per CONCH build.

    "auto" (the default) looks each benchmark up in CONCH_RES, so one command
    reproduces the paper's CONCH row; an explicit size forces a single build and
    is what the A/B above was measured with.
    """
    if requested != "auto":
        return [(int(requested), list(datasets))]
    groups = {}
    for d in datasets:
        groups.setdefault(CONCH_RES[d], []).append(d)
    return sorted(groups.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(ROOTS),
                    choices=list(ROOTS))
    ap.add_argument("--modes", nargs="+", default=["syn", "nosyn"],
                    choices=["syn", "nosyn"])
    ap.add_argument("--models", nargs="+", default=["CONCH", "QuiltNet", "PLIP", "CLIP"],
                    choices=["CONCH", "QuiltNet", "PLIP", "CLIP"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--conch-image-size", default="auto",
                    help="CONCH input resolution: 'auto' (default) picks it per "
                         "benchmark from CONCH_RES, or give 224 / 448 to force one")
    a = ap.parse_args()
    if a.conch_image_size != "auto" and not a.conch_image_size.isdigit():
        ap.error("--conch-image-size must be 'auto' or an integer")
    for d in a.datasets:
        assert os.path.isdir(ROOTS[d]), (
            f"missing root for {d}: {ROOTS[d]} (set PAL_DATA_ROOT or symlink data/)")
        if "syn" in a.modes:
            assert d in DATASETS_TO_SYNONYMS, f"no synonyms registered for {d}"
    kw = dict(modes=a.modes, bs=a.batch_size)

    if "CONCH" in a.models:
        try:
            from conch.open_clip_custom import (create_model_from_pretrained,
                                                get_tokenizer, tokenize)
            tokh = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
            for size, names in conch_resolution_groups(a.datasets, a.conch_image_size):
                # force_image_size: conch_ViT-B-16.json declares image_size 448
                # and create_model_from_pretrained builds the eval transform
                # from it, so omitting this upsamples every tile to 448.
                m, pp = create_model_from_pretrained(
                    "conch_ViT-B-16", "hf_hub:MahmoodLab/conch", hf_auth_token=tokh,
                    force_image_size=size)
                m = m.to(dev).eval()
                tk = get_tokenizer()
                run_model("CONCH", pp,
                          lambda x: m.encode_image(x.to(dev), proj_contrast=True,
                                                   normalize=True),
                          lambda pl: m.encode_text(tokenize(texts=pl, tokenizer=tk).to(dev)),
                          datasets=names, note=f"  [r{size}]", **kw)
                del m
                torch.cuda.empty_cache()
        except Exception as e:
            print("CONCH FAILED:", repr(e), flush=True)

    if "QuiltNet" in a.models:
        try:
            import open_clip
            HUB = "hf-hub:wisdomik/QuiltNet-B-32"
            m, _, pp = open_clip.create_model_and_transforms(HUB)
            m = m.to(dev).eval()
            tk = open_clip.get_tokenizer(HUB)
            run_model("QuiltNet", pp, lambda x: m.encode_image(x.to(dev)),
                      lambda pl: m.encode_text(tk(pl).to(dev)),
                      datasets=a.datasets, **kw)
        except Exception as e:
            print("QuiltNet FAILED:", repr(e), flush=True)

    if "PLIP" in a.models:
        try:
            from transformers import CLIPModel, CLIPProcessor
            pm = CLIPModel.from_pretrained("vinid/plip").to(dev).eval()
            proc = CLIPProcessor.from_pretrained("vinid/plip")

            def ppp(pil):
                return proc(images=pil, return_tensors="pt")["pixel_values"][0]

            def et(pl):
                tt = proc(text=pl, return_tensors="pt", padding="max_length",
                          max_length=77, truncation=True).to(dev)
                return pm.get_text_features(**tt)

            run_model("PLIP", ppp, lambda x: pm.get_image_features(pixel_values=x.to(dev)),
                      et, datasets=a.datasets, **kw)
        except Exception as e:
            print("PLIP FAILED:", repr(e), flush=True)

    if "CLIP" in a.models:
        try:
            import open_clip
            # "ViT-B-16-quickgelu", NOT "ViT-B-16": the OpenAI weights were
            # trained with QuickGELU, and since open_clip 2.24 the plain
            # ViT-B-16 config sets quick_gelu=False, so pairing it with
            # pretrained="openai" silently runs nn.GELU where QuickGELU was
            # trained. open_clip says so out loud -- "QuickGELU mismatch between
            # final model config (quick_gelu=False) and pretrained tag 'openai'
            # (quick_gelu=True)". Measured A/B (ViT-B-16 -> -quickgelu):
            #   crc100k nosyn  bacc 0.247 -> 0.264   f1w 0.206 -> 0.199
            #   crc100k syn    bacc 0.214 -> 0.271   f1w 0.191 -> 0.247
            #   sicap   nosyn  bacc 0.210 -> 0.202   f1w 0.037 -> 0.192
            #   sicap   syn    bacc 0.304 -> 0.277   f1w 0.088 -> 0.093
            # Balanced accuracy is mixed but weighted F1 and plain accuracy
            # improve sharply (sicap nosyn acc 0.098 -> 0.221): the mismatched
            # model was collapsing onto a minority class, which inflates
            # macro-recall while predicting almost nothing correctly. The
            # correct pairing is the model's native spec, so it is what we run.
            ARCH = "ViT-B-16-quickgelu"
            m, _, pp = open_clip.create_model_and_transforms(ARCH, pretrained="openai")
            m = m.to(dev).eval()
            tk = open_clip.get_tokenizer(ARCH)
            run_model("CLIP", pp, lambda x: m.encode_image(x.to(dev)),
                      lambda pl: m.encode_text(tk(pl).to(dev)),
                      datasets=a.datasets, **kw)
        except Exception as e:
            print("CLIP FAILED:", repr(e), flush=True)
    print("VLM_PATHOLOGY_ZS_DONE", flush=True)


if __name__ == "__main__":
    main()
