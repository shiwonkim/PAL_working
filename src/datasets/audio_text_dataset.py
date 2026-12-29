"""Audio–text datasets (Stage 1) — the audio analogue of the image–text datasets.

Same contract the image datasets expose so the feature pipeline can reuse it:
``.df`` (pandas), settable ``.transform`` (path -> fixed-length 16 kHz waveform, from
``audio_models._WaveformTransform``), ``apply_tokenizer`` building ``self.tokens``,
``__getitem__(i) -> (waveform, caption)`` where caption is a tokenized dict (tokenizer
set) or the raw string. Retrieval groups by ``audio_path`` (one clip = many captions),
exactly as the image side groups by ``image_path``.

- ``ClothoDataset``  — eval/dev. 5 captions per clip → one row per (clip, caption),
  ``audio_path`` repeated 5× (mirrors the COCO-eval cache layout so
  ``src/evaluation/retrieval.py`` works unchanged with ``image_column="audio_path"``).
- ``WavCapsDataset`` — training. WavCaps AudioSet_SL, 1 caption/clip, with the authors'
  blacklists applied to drop clips overlapping the eval sets (AudioCaps test, VGGSound),
  so Stage1 §6's "train ∩ eval == ∅" holds by construction.
"""

import json
import os
from typing import List, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset

from .coco_dataset import LoadingType


class AudioTextDataset(Dataset):
    """Base: rows of (audio_path, caption). Subclasses just build ``self.df``."""

    def __init__(self, df: pd.DataFrame, transform=None, tokenizer=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.tokenizer = tokenizer
        # Lets the feature pipeline skip audio decode during text extraction
        # (set to TXT_ONLY by FeatureStore.get_text_features), so extraction order
        # no longer has to be text-before-audio to avoid 92k wasted flac decodes.
        self.loading_type = LoadingType.STANDARD
        self.apply_tokenizer()

    def apply_tokenizer(self):
        if self.tokenizer is not None:          # see __getitem__: truthiness is O(vocab)
            max_length = getattr(self, "max_length", None)
            self.tokens = self.tokenizer(
                list(self.df["caption"].values),
                padding="longest",
                truncation=max_length is not None,
                max_length=max_length,
                return_tensors="pt",
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if self.loading_type == LoadingType.TXT_ONLY:
            audio = torch.tensor(0.0)              # text-only pass: skip flac decode
        elif self.transform:
            audio = self.transform(row["audio_path"])
        else:
            audio = row["audio_path"]
        # `is not None`, NOT truthiness: a HuggingFace tokenizer defines __len__ but
        # not __bool__, so `if self.tokenizer:` falls back to len(tokenizer), which
        # rebuilds the full vocab dict on every call. Measured on Qwen2.5-0.5B
        # (151,665 entries): 36.5 ms PER SAMPLE -> 55 min over the 90,081-row text
        # pass, i.e. ~99.8% of __getitem__ (everything else sums to 0.06 ms).
        if self.tokenizer is not None:
            caption = {k: v[idx] for k, v in self.tokens.items()}
        else:
            caption = row["caption"]
        return audio, caption

    @staticmethod
    def collate_fn(batch):
        audios, captions = zip(*batch)
        audios = torch.stack(audios, dim=0) if isinstance(audios[0], torch.Tensor) else list(audios)
        if isinstance(captions[0], dict):
            captions = {k: torch.stack([c[k] for c in captions], 0) for k in captions[0]}
        else:
            captions = list(captions)
        return audios, captions


class ClothoDataset(AudioTextDataset):
    """Clotho v2.1 (Zenodo 4783391). ``split`` ∈ {development, validation, evaluation}.

    Expects extracted audio at ``{root}/{split}/{file_name}`` and captions at
    ``{root}/clotho_captions_{split}.csv`` (cols ``file_name, caption_1..5``).
    """

    SPLIT_DIR = {"development": "development", "validation": "validation",
                 "evaluation": "evaluation"}

    def __init__(self, root, split="evaluation", transform=None, tokenizer=None,
                 captions_csv=None):
        csv = captions_csv or os.path.join(root, f"clotho_captions_{split}.csv")
        raw = pd.read_csv(csv)
        audio_dir = os.path.join(root, self.SPLIT_DIR[split])
        cap_cols = [c for c in raw.columns if c.startswith("caption_")]
        rows = []
        for _, r in raw.iterrows():
            ap = os.path.join(audio_dir, r["file_name"])
            for c in cap_cols:                       # explode: one row per caption
                rows.append({"audio_path": ap, "caption": str(r[c]).strip()})
        super().__init__(pd.DataFrame(rows), transform=transform, tokenizer=tokenizer)


class WavCapsDataset(AudioTextDataset):
    """WavCaps AudioSet_SL (cvssp/WavCaps) for training. 1 caption/clip.

    ``blacklists`` are the authors' exclusion files (json, dict with an ``AudioSet``
    list of ``Y<ytid>`` ids). Any clip whose id matches is dropped — use
    ``blacklist_exclude_test_ac.json`` (AudioCaps test) + ``…_ub8k_esc50_vggsound.json``
    (VGGSound) so training never sees a §4.1/§4.3 eval clip.

    ``audio_dir`` holds the extracted clips; ``_resolve`` maps a json id
    (``Y<ytid>.wav``) to the real file (extension may differ, e.g. ``.flac``).

    **Reproducible split across servers** (findings §1): the train/val split is
    fixed on the post-blacklist clip list (exactly ``expect_n`` clips) BEFORE the
    missing-audio / corrupt-clip drops, via ``seed``. So a missing/dropped clip
    only removes itself — it never shifts split membership. ``expect_n`` (e.g.
    92,586 for test_ac+vggsound) is asserted so an incomplete blacklist/json fails
    loudly instead of silently re-splitting. 0.0 s (corrupt, all-silence) clips are
    dropped; ``duration`` is kept so the feature extractor can build a padding mask.
    """

    def __init__(self, captions_json, audio_dir, blacklists: Optional[List[str]] = None,
                 split: str = "all", val_size: int = 2500, seed: int = 42,
                 expect_n: Optional[int] = None, transform=None, tokenizer=None):
        d = json.load(open(captions_json))
        data = d["data"] if isinstance(d, dict) and "data" in d else d

        # Both json ids and blacklist entries are "Y<ytid>.wav"; normalize by
        # dropping the audio extension only (keep the leading Y) and match.
        def _norm(x):
            return x[:-5] if x.endswith(".flac") else (x[:-4] if x.endswith((".wav", ".mp3")) else x)

        banned = set()
        for bl in (blacklists or []):
            b = json.load(open(bl))
            entries = b.get("AudioSet", []) if isinstance(b, dict) else b
            banned.update(_norm(x) for x in entries)

        kept = [e for e in data if _norm(e["id"]) not in banned]
        self.n_dropped_blacklist = len(data) - len(kept)
        if expect_n is not None:
            assert len(kept) == expect_n, (
                f"post-blacklist clips = {len(kept)} != expected {expect_n}; "
                "blacklist/json mismatch would silently change the train/val split"
            )

        # Deterministic split on the FULL post-blacklist list (before any drop).
        if split in ("train", "val"):
            perm = torch.randperm(len(kept), generator=torch.Generator().manual_seed(seed))
            val_pos = set(perm[:val_size].tolist())
            want_val = split == "val"
            sel = [e for i, e in enumerate(kept) if (i in val_pos) == want_val]
        elif split == "all":
            sel = kept
        else:
            raise ValueError(f"split must be train/val/all, got {split!r}")

        rows, missing, dropped_zero = [], 0, 0
        for e in sel:
            dur = float(e.get("duration", 10.0))
            if dur <= 0.0:                       # corrupt all-silence clip
                dropped_zero += 1
                continue
            ap = self._resolve(audio_dir, e["id"])
            if ap is None:
                missing += 1
                continue
            rows.append({"audio_path": ap, "caption": str(e["caption"]).strip(),
                         "id": e["id"], "duration": dur})
        self.n_missing_audio = missing
        self.n_dropped_zero = dropped_zero
        super().__init__(pd.DataFrame(rows), transform=transform, tokenizer=tokenizer)

    @staticmethod
    def _resolve(audio_dir, clip_id):
        stem = clip_id[:-4] if clip_id.endswith(".wav") else clip_id
        for ext in (".flac", ".wav", ".mp3"):
            p = os.path.join(audio_dir, stem + ext)
            if os.path.exists(p):
                return p
        return None
