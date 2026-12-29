"""Stage 0b §15.1d — shared sampling on the Karpathy TEST split.

§3jc found the eval samples came from CocoCaptionDataset-train — the very pairs the
alignment checkpoints trained on, so a train-split "dev image" is one alignment has
seen. Text-only dev (§3b~§3k) stays as-is (LLM frozen, no leakage), but every
IMAGE experiment and the eval-200 report must use the held-out Karpathy test split.

This module centralizes:
  * karpathy_test_split : image-unit, non-overlapping dev/eval, token∈[lo,hi] filter.
  * image_feats_257     : the cached 257-token (CLS + 256 patch) DINOv2 features,
                          sliced by the SAME row as the text cache (verified aligned)
                          — identical preprocessing to training / official retrieval.
  * pooled_profile      : the real alignment forward (ASP/CAP pooled, L2-normed).
  * assert_disjoint_images : guard that a stat/ridge pool shares no image with held sets.

The test caches are the same ones §3jb used to reproduce the preprint's 53.2%.
"""

from __future__ import annotations

import torch

FEAT = "results/features"
TEST_TXT = f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23.npy"
TEST_IMG = f"{FEAT}/vit_large_patch14_dinov2.lvd142m-coco_karpathy-eval-none_layer-23-r224.npy"
TEST_MASK = f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23_mask.npy"


def _load(path, key="features"):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return d[key] if isinstance(d, dict) and key in d else d


def karpathy_test_df():
    """DataFrame (image_path, captions), one row per caption, 25010 rows / 5000 imgs."""
    return torch.load(TEST_TXT, map_location="cpu", weights_only=False, mmap=True)["dataframe"]


def karpathy_test_split(tok, n_dev=50, n_eval=200, lo=6, hi=20, seed=0):
    """Image-unit dev/eval from the TEST split, non-overlapping.

    One caption per image (first), kept only if its token count is in [lo, hi].
    Deterministic (seed). Returns {'dev': [...], 'eval': [...]} where each record is
    {caption, image_path, row (first cache-row index for that image), refs (all caps)}.
    dev and eval are DISJOINT image sets (dev taken first, eval from the remainder).
    """
    df = karpathy_test_df().reset_index(drop=True)
    first_row = df.drop_duplicates("image_path", keep="first")
    refs = df.groupby("image_path")["captions"].apply(list)

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(first_row), generator=g).tolist()
    rows = first_row.index.tolist()
    ips = first_row["image_path"].tolist()
    caps = first_row["captions"].tolist()

    picked = []
    for o in order:
        c = caps[o]
        ntok = len(tok(c, add_special_tokens=False)["input_ids"])
        if lo <= ntok <= hi:
            picked.append({"caption": c, "image_path": ips[o],
                           "row": rows[o], "refs": refs[ips[o]]})
        if len(picked) >= n_dev + n_eval:
            break
    if len(picked) < n_dev + n_eval:
        raise RuntimeError(f"only {len(picked)} captions pass token∈[{lo},{hi}] "
                           f"(need {n_dev + n_eval})")
    return {"dev": picked[:n_dev], "eval": picked[n_dev:n_dev + n_eval]}


def image_feats_257(records):
    """Cached DINOv2 features (N, 257, 1024) for the given records, by cache row."""
    img = _load(TEST_IMG)
    rows = torch.tensor([r["row"] for r in records])
    return img[rows].clone()


def text_feats(records):
    """Cached text features (N, T, 896) and mask (N, T) for the records, by cache row."""
    txt = _load(TEST_TXT)
    mask = _load(TEST_MASK, "mask")
    rows = torch.tensor([r["row"] for r in records])
    return txt[rows].clone(), mask[rows].clone()


@torch.no_grad()
def pooled_profile(layer, feats, mask=None, device="cuda", bs=256):
    """Real alignment forward over FULL tokens (257 img / all txt) -> (N, K) L2-normed.
    Same path §3jb used; for image pass the 257-token feats (CLS included)."""
    out = []
    for i in range(0, feats.shape[0], bs):
        z = feats[i:i + bs].float().to(device)
        m = None if mask is None else mask[i:i + bs].to(device)
        out.append(layer(z, m).cpu())
    return torch.cat(out, 0)


def assert_disjoint_images(pool_image_paths, *held_record_lists, name="pool"):
    """Raise if any image_path in a stat/ridge pool also appears in a held set."""
    pool = set(pool_image_paths)
    for held in held_record_lists:
        held_ips = {r["image_path"] if isinstance(r, dict) else r for r in held}
        overlap = pool & held_ips
        if overlap:
            raise AssertionError(f"{name} shares {len(overlap)} image(s) with a held "
                                 f"set, e.g. {next(iter(overlap))}")
