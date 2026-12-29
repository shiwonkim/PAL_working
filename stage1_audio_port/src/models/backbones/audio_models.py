"""Audio encoder loader for feature extraction — mirror of ``vision_models.load_lvm``.

Builds a frozen BEATs encoder (self-supervised ``BEATs_iter3.pt``) plus a waveform
transform, set up to return per-block token features so Stage 1 can pick a BEATs
layer by mutual-kNN (``Stage1_spec.md`` §2.3). ``BEATs.extract_features`` only yields
the final block; here we run the transformer with ``tgt_layer`` set to collect every
block output, exposed in the SAME contract the timm/DINOv2 path returns: an ordered
dict of ``(B, T, D)`` per layer. BEATs has NO prefix/CLS token (patches only), so
``num_prefix_tokens == 0`` (contrast DINOv2's 1).

Layer indexing (mirrors DINOv2 ``hidden_states``): ``layer.0`` is the pre-block patch
embedding, ``layer.{i+1}`` is the output of transformer block ``i`` (i = 0..L-1), so a
12-layer BEATs exposes ``layer.0`` .. ``layer.12`` (13 entries).

Input to the wrapped model is a batch of 16 kHz mono waveforms ``(B, n_samples)``;
the transform loads an audio file, resamples to 16 kHz mono, and crops/pads to a
fixed ``clip_seconds`` window (default 10 s, matching BEATs' AudioSet pretraining and
Stage1 §1 → 496 tokens). BEATs' own ``preprocess`` turns the waveform into kaldi fbank.
"""

import torch

from src.models.backbones.beats.BEATs import BEATs, BEATsConfig

SAMPLE_RATE = 16000


class _WaveformTransform:
    """Picklable path -> fixed-length 16 kHz mono waveform (n_samples,) float tensor."""

    def __init__(self, clip_seconds: float = 10.0, sample_rate: int = SAMPLE_RATE):
        self.clip_seconds = clip_seconds
        self.sample_rate = sample_rate
        self.target_len = int(round(clip_seconds * sample_rate)) if clip_seconds else None

    def __call__(self, path):
        import torchaudio
        wav, sr = torchaudio.load(path)                 # (C, n), float in [-1, 1]
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)             # -> mono
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.squeeze(0)                            # (n,)
        if self.target_len is not None:
            n = wav.shape[0]
            if n >= self.target_len:
                wav = wav[: self.target_len]            # crop from start
            else:
                wav = torch.nn.functional.pad(wav, (0, self.target_len - n))
        return wav.float()


class BEATsFeatureExtractor(torch.nn.Module):
    """Wrap BEATs to return ``{f"layer.{i}": (B, T, D)}`` for every block (0 = embed)."""

    num_prefix_tokens = 0

    def __init__(self, beats: BEATs):
        super().__init__()
        self.beats = beats
        self.n_layers = beats.cfg.encoder_layers
        # token-level valid mask from the last forward (True=valid, repo convention),
        # or None when no padding_mask was passed. Read by get_audio_features.
        self.last_valid_mask = None

    @torch.no_grad()
    def forward(self, source: torch.Tensor, padding_mask=None):
        """``padding_mask`` is a sample-level mask (B, n_samples), **True = padding**
        (BEATs convention, matching zero-padded tails of short clips). The returned
        per-layer features are unchanged; the token-level VALID mask is stashed on
        ``self.last_valid_mask`` with the repo convention (**True = valid**, i.e. the
        inverse of BEATs') so it can feed ``PALAlignmentLayer(mask=…)`` directly."""
        b = self.beats
        fbank = b.preprocess(source)                    # (B, T_frames, n_mels)
        frame_pad = None
        if padding_mask is not None:
            frame_pad = b.forward_padding_mask(fbank, padding_mask)   # (B, T_frames) True=padding
        n_mels = fbank.shape[-1]
        fbank = fbank.unsqueeze(1)
        x = b.patch_embedding(fbank)
        x = x.reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)     # (B, time*freq, C), time-major
        x = b.layer_norm(x)
        # Tokens are (time_patch x freq_patch) flattened TIME-MAJOR (t -> time=t//F, freq=t%F).
        # A short clip zero-pads the TIME axis, so a padded time-patch kills its whole freq
        # column => valid_tokens is a multiple of F. BEATs' own forward_padding_mask does a flat
        # (T_tokens, k) reshape that ignores this 2D layout (masks the wrong tokens, not multiples
        # of F); reduce per time-patch and expand x F instead.
        token_pad = None
        if frame_pad is not None:
            ps = b.input_patch_size
            freq_p = n_mels // ps
            time_p = x.shape[1] // freq_p
            use = time_p * ps
            tp_pad = frame_pad[:, :use].reshape(frame_pad.shape[0], time_p, ps).all(-1)  # (B,time_p)
            token_pad = tp_pad.repeat_interleave(freq_p, dim=1)                          # (B, T_tokens)
        # invert to repo convention (True=valid) for PAL's masked_fill(~mask, -inf)
        self.last_valid_mask = None if token_pad is None else (~token_pad.bool())
        if b.post_extract_proj is not None:
            x = b.post_extract_proj(x)
        x = b.dropout_input(x)
        # tgt_layer=last collects [pre-block, out_block0, ..., out_block_{L-1}] in T,B,C
        _, layer_results = b.encoder.extract_features(
            x, padding_mask=token_pad, tgt_layer=self.n_layers - 1
        )
        return {f"layer.{i}": feat.transpose(0, 1) for i, (feat, _) in enumerate(layer_results)}


def load_audio_encoder(ckpt_path, device="cpu", clip_seconds: float = 10.0):
    """Build a frozen BEATs encoder + waveform transform yielding per-block features.

    Returns ``(audio_model, transform)``. ``audio_model`` maps a 16 kHz mono waveform
    batch ``(B, n_samples)`` to an ordered dict of per-layer token features
    ``(B, T, D)``. ``transform`` maps an audio file path to a fixed-length waveform.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = BEATsConfig(ckpt["cfg"])
    if cfg.finetuned_model:
        raise ValueError(
            f"{ckpt_path} is a fine-tuned BEATs (predictor head present); Stage 1 "
            "requires the self-supervised checkpoint (e.g. BEATs_iter3.pt)."
        )
    model = BEATs(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return BEATsFeatureExtractor(model).to(device).eval(), _WaveformTransform(clip_seconds)
