"""Flickr-SoundNet paired image/audio eval set for Stage 1 §4.3 (audio<->image).

The standard ~5,000-pair Flickr-SoundNet test set (Senocak et al., sound-source
localization). Each Flickr video id has one center frame (``<id>.jpg``, 256x256)
and one audio track (``<id>.wav``, 22.05kHz mono ~20s). There are NO class labels
(the annotations are localization bboxes), so §4.3's class-match P@1 / class-balanced
sampling / text-routed reference are N/A — only instance A2I/I2A R@k + chance apply.

Training never sees audio-image pairs; this set is eval-only. One shared, id-sorted
pair list drives both the image and audio views so feature-cache row i of each view
is the same pair (the cross-modal retrieval positive).
"""
from __future__ import annotations

import glob
import os
from typing import Optional

import pandas as pd
import soundfile as sf
import torch
from PIL import Image
from torch.utils.data import Dataset

from .audio_text_dataset import AudioTextDataset


def build_pairs(root: str) -> pd.DataFrame:
    """Scan ``<root>/Data/**`` for ``<id>.jpg`` + ``<id>.wav`` and pair by id.

    Returns an id-sorted DataFrame ``[id, image_path, audio_path, duration]`` with
    exactly the ids present as BOTH a jpg and a wav (the mp3 duplicates are ignored).
    """
    data_root = os.path.join(root, "Data")
    jpg = {os.path.splitext(os.path.basename(p))[0]: p
           for p in glob.glob(os.path.join(data_root, "**", "*.jpg"), recursive=True)}
    wav = {os.path.splitext(os.path.basename(p))[0]: p
           for p in glob.glob(os.path.join(data_root, "**", "*.wav"), recursive=True)}
    ids = sorted(set(jpg) & set(wav))
    rows = [(i, jpg[i], wav[i], sf.info(wav[i]).duration) for i in ids]
    df = pd.DataFrame(rows, columns=["id", "image_path", "audio_path", "duration"])
    return df


class FlickrSoundNetAudioDataset(AudioTextDataset):
    """Audio view: yields ``(waveform, id)``. ``caption`` holds the id (no text used
    here — it is only a harmless placeholder so the AudioTextDataset base works). The
    ``duration`` column lets FeatureStore build a padding mask; clips are ~20s >=
    clip_seconds so the waveform transform only crops (mask ends up all-valid)."""

    def __init__(self, root=None, df: Optional[pd.DataFrame] = None,
                 transform=None, tokenizer=None):
        if df is None:
            df = build_pairs(root)
        df = df[["audio_path", "duration"]].copy()
        df["caption"] = df.index.astype(str)  # placeholder; cross-modal uses no text
        super().__init__(df, transform=transform, tokenizer=tokenizer)
        self.name = None


class FlickrSoundNetImageDataset(Dataset):
    """Image view: yields ``(image_tensor, id)``. Set ``.transform`` (e.g.
    ``get_default_transforms()``) before feature extraction, mirroring how the image
    eval datasets are pre-transformed. Row order matches the audio view (shared df)."""

    def __init__(self, root=None, df: Optional[pd.DataFrame] = None, transform=None):
        if df is None:
            df = build_pairs(root)
        self.df = df[["image_path"]].reset_index(drop=True)
        self._transform = transform
        self.name = None

    @property
    def transform(self):
        return self._transform

    @transform.setter
    def transform(self, t):
        self._transform = t

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int):
        image = Image.open(self.df.iloc[index]["image_path"]).convert("RGB")
        if self._transform is not None:
            image = self._transform(image)
        return image, index
