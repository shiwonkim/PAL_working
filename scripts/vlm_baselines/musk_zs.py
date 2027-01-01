"""MUSK (Nature 2025) zero-shot classification on the pathology benchmarks.

Same protocol and the same --datasets / --modes as `vlm_pathology_zs.py`: 22 CONCH
templates x {single class name / per-class synonyms}, prototype = renormalised
mean of the unit prompt embeddings, cosine argmax. MUSK needs its own process
because it pins torch 2.0.1 / timm 0.9.8, which the `vlm_eval` env cannot
satisfy; run it in the `musk` env (see musk_env_setup.sh).

Usage:
  CUDA_VISIBLE_DEVICES=1 python scripts/vlm_baselines/musk_zs.py \
      --datasets crc100k sicap lc25000_lung lc25000_colon lc25000
"""
import argparse, os, sys, json, numpy as np, torch, torchvision
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
from timm.models import create_model
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score)
from transformers import XLMRobertaTokenizer
# scripts/vlm_baselines/<this file> -> repo root
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
from src.evaluation.zero_shot_metadata import DATASETS_TO_CLASSES, DATASETS_TO_SYNONYMS
from musk import utils, modeling  # noqa: F401 (registers musk_large_patch16_384)

dev = "cuda"
# Repo-relative by default, like vlm_pathology_zs.py; override with PAL_DATA_ROOT.
DATA = os.environ.get("PAL_DATA_ROOT", os.path.join(_REPO, "data"))
# same roots / class orders as scripts/vlm_baselines/vlm_pathology_zs.py
ROOTS = {
    "crc100k":       f"{DATA}/crc100k/CRC-VAL-HE-7K",
    "sicap":         f"{DATA}/sicap/eval",
    "lc25000_lung":  f"{DATA}/lc25000/lung",
    "lc25000_colon": f"{DATA}/lc25000/colon",
    # combined 5-way task: directory symlinks into the two per-organ trees
    "lc25000":       f"{DATA}/lc25000/all5",
}
_ap = argparse.ArgumentParser()
_ap.add_argument("--datasets", nargs="+", default=["crc100k", "sicap"],
                 choices=["crc100k", "sicap", "lc25000_lung", "lc25000_colon", "lc25000"])
_ap.add_argument("--modes", nargs="+", default=["nosyn", "syn"], choices=["nosyn", "syn"])
# MUSK's attention materialises a full fp32 (B, 16, 577, 577) score tensor per
# layer -- no SDPA/flash path -- so VRAM scales steeply with the batch: measured
# peak allocation is 1.26 GiB for the fp16 weights alone, then 1.65/2.04/2.43/
# 2.81 GiB at batch 8/16/24/32. Batch size does not touch the result (per-image
# embeddings, no batch statistics), so drop it to share a busy GPU.
_ap.add_argument("--batch-size", type=int, default=64)
ARGS = _ap.parse_args()
TEMPLATES = [t.replace("CLASSNAME", "{}") for t in
             json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "conch_crc100k_prompts.json")))["0"]["templates"]]
SPM = "/home/shiwon/MUSK/musk/models/tokenizer.spm"
if not os.path.exists(SPM):
    from huggingface_hub import hf_hub_download
    SPM = hf_hub_download("xiangjx/musk", "tokenizer.spm")

# ---- load model ----
model = create_model("musk_large_patch16_384")
utils.load_model_and_may_interpolate("hf_hub:xiangjx/musk", model, 'model|module', '')
model = model.to(dev, dtype=torch.float16).eval()
tokenizer = XLMRobertaTokenizer(SPM)

transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize(384, interpolation=3, antialias=True),
    torchvision.transforms.CenterCrop((384, 384)),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN, std=IMAGENET_INCEPTION_STD),
])

@torch.no_grad()
def enc_txt(texts):
    embs = []
    for i in range(0, len(texts), 256):
        chunk = texts[i:i+256]
        ids, pads = [], []
        for t in chunk:
            tid, pad = utils.xlm_tokenizer(t, tokenizer, max_len=100)
            ids.append(tid); pads.append(pad)
        ids = torch.tensor(ids).to(dev); pads = torch.tensor(pads).to(dev)
        e = model(text_description=ids, padding_mask=pads, with_head=True,
                  out_norm=True, return_global=True)[1]
        embs.append(e.float().cpu())
    return torch.cat(embs)

@torch.no_grad()
def enc_img(x):
    return model(image=x.to(dev, dtype=torch.float16), with_head=True, out_norm=True,
                 ms_aug=False, return_global=True)[0].float()

def protos_common(cn):
    W = []
    for c in cn:
        e = enc_txt([t.format(c) for t in TEMPLATES]); e = e / e.norm(dim=-1, keepdim=True)
        p = e.mean(0); W.append(p / p.norm())
    return torch.stack(W, 1).to(dev)

def protos_syn(groups):
    W = []
    for syns in groups:
        pl = [t.format(s) for s in syns for t in TEMPLATES]
        e = enc_txt(pl); e = e / e.norm(dim=-1, keepdim=True)
        p = e.mean(0); W.append(p / p.norm())
    return torch.stack(W, 1).to(dev)

@torch.no_grad()
def embed_images(root):
    """One image pass per dataset, shared by every prompt setting (MUSK is the
    384px model, so this is where the saving is biggest)."""
    ds = ImageFolder(root, transform=transform); E, Y = [], []
    for imgs, y in DataLoader(ds, batch_size=ARGS.batch_size, num_workers=8):
        ie = enc_img(imgs); ie = ie / ie.norm(dim=-1, keepdim=True)
        E.append(ie.float().cpu()); Y.append(np.asarray(y))
    return torch.cat(E), np.concatenate(Y)

def score(E, y, protos):
    """as in `vlm_pathology_zs.score`."""
    p = (E.to(dev) @ protos).argmax(1).cpu().numpy()
    return (accuracy_score(y, p), balanced_accuracy_score(y, p),
            f1_score(y, p, average="weighted"),
            cohen_kappa_score(y, p, weights="quadratic"), len(y))

for name in ARGS.datasets:
    E, y = embed_images(ROOTS[name])
    for mode in ARGS.modes:
        protos = (protos_syn(DATASETS_TO_SYNONYMS[name]) if mode == "syn"
                  else protos_common(DATASETS_TO_CLASSES[name]))
        mic, mac, f1w, kq, n = score(E, y, protos)
        print(f"MUSK {name:14s} [{mode:5s}]: micro={mic:.3f}  macro={mac:.3f}  "
              f"f1w={f1w:.3f}  kq={kq:.3f}  (n={n})", flush=True)
print("MUSK_ZS_DONE")
