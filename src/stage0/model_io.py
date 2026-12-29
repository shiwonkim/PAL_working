"""Qwen causal-LM loading + layer-L hidden-state injection hook (Stage 0).

Index convention (asserted by verify_identity.py): the HF
``output_hidden_states`` tuple has ``hidden_states[0]`` = embedding output,
``hidden_states[l]`` (1 <= l <= 23) = INPUT to ``model.model.layers[l]`` (= output
of layer l-1), ``hidden_states[24]`` = after the final RMSNorm (unused). Injection
replaces the input to ``model.model.layers[L]`` via a forward pre-hook.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN = "Qwen/Qwen2.5-0.5B"


def load_qwen_lm(device: str = "cuda", dtype=torch.bfloat16, name: str = QWEN):
    """Full causal LM (with lm_head) + tokenizer, eval mode, hidden states on.

    Qwen's base tokenizer adds NO special tokens (no BOS/EOS) for plain text —
    captions go in verbatim, matching the ReLATE alignment feature extraction.
    """
    tok = AutoTokenizer.from_pretrained(name)
    # eager attention: the fused SDPA (mem-efficient/flash) kernels aren't
    # available for bf16 on this GPU ("cutlassF: no kernel") and eager is exact
    # + hook-friendly; negligible cost for 0.5B + short sequences.
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, attn_implementation="eager"
    )
    model.to(device).eval()
    model.config.output_hidden_states = True
    return model, tok


class LayerLInjector:
    """Forward pre-hook on ``model.model.layers[L]`` that overwrites a SLICE of
    the layer's INPUT hidden state with a precomputed tensor. ``set(h_slice,
    start_pos, prompt_len)`` places ``h_slice`` (B, w, D) at positions
    ``[start_pos : start_pos+w]``, leaving every other position natural (so with
    a width-1 slice the downstream tokens still propagate through the real
    forward and attend to the injected slot). Prefill-only: the hook fires only
    when the incoming sequence length equals ``prompt_len``, so ``generate()``'s
    decode steps (seq len 1) pass through and the KV cache carries the injection.

    position 0 (attention sink) is preserved by using ``start_pos >= 1``.

        with LayerLInjector(model, L) as inj:
            inj.set(h_slice, start_pos=1, prompt_len=T)
            out = model(input_ids=..., attention_mask=...)
    """

    def __init__(self, model, L: int):
        self.layer = model.model.layers[L]
        self.L = L
        self.h: torch.Tensor | None = None
        self.start_pos = 1
        self.prompt_len = None
        self._handle = None

    def set(self, h_slice: torch.Tensor, start_pos: int = 1, prompt_len=None,
            fire="exact") -> None:
        """``h_slice`` (B, w, D) -> positions [start_pos : start_pos+w]. ``fire`` picks
        when the hook replaces:
          - ``"exact"`` (default, Stage 0): only when incoming seq len == ``prompt_len``.
          - ``"index"`` (Stage 0b prompt-transfer): whenever the incoming seq is long
            enough to contain the slot (``seq_len > start_pos+w-1``), so teacher-forcing
            over a concatenated prompt+caption sequence still patches the slot, while a
            decode step (``seq_len == 1``) passes through. ``prompt_len`` ignored.
        ``prompt_len`` defaults to ``start_pos + w`` for ``exact``."""
        self.h = h_slice
        self.start_pos = start_pos
        self.fire = fire
        self.prompt_len = (
            prompt_len if prompt_len is not None else start_pos + h_slice.shape[1]
        )

    def clear(self) -> None:
        self.h = None

    def _hook(self, module, args, kwargs):
        if self.h is None:
            return None
        hs = args[0] if args else kwargs.get("hidden_states")
        if hs is None:
            return None
        w = self.h.shape[1]
        if getattr(self, "fire", "exact") == "index":
            if hs.shape[1] <= self.start_pos + w - 1:
                return None  # decode step / too short to hold the slot -> pass through
        elif hs.shape[1] != self.prompt_len:
            return None  # exact mode: decode step / length mismatch -> pass through
        new = hs.clone()
        new[:, self.start_pos : self.start_pos + w, :] = self.h.to(
            dtype=hs.dtype, device=hs.device
        )
        if args:
            return (new,) + tuple(args[1:]), kwargs
        kwargs = {**kwargs, "hidden_states": new}
        return args, kwargs

    def __enter__(self):
        self._handle = self.layer.register_forward_pre_hook(
            self._hook, with_kwargs=True
        )
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.h = None


@torch.no_grad()
def forward_capture(model, input_ids, attention_mask):
    """Forward pass returning (logits, hidden_states tuple). No grad."""
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    return out.logits, out.hidden_states
