"""Stage 0 §6.1 — identity-hook gate.

Validates the layer-index convention + injection mechanism BEFORE any anchor /
round-trip work. For each candidate layer L:

  - capture H_L = hidden_states[L] from a clean forward (= input to layers[L]);
  - re-run with the pre-hook overwriting layers[L] input with H_L (positions>=1);
  - the output logits must match the clean run within bf16 error (identity).

Negative control: overwriting with hidden_states[L+1] (the WRONG tensor) must
change the logits — otherwise the test has no discriminative power.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.verify_identity
"""

from __future__ import annotations

import torch

from src.stage0.model_io import LayerLInjector, forward_capture, load_qwen_lm

CAPTIONS = [
    "A very clean and well decorated empty bathroom",
    "A panoramic view of a kitchen and all of its appliances.",
    "A blue and white bathroom with butterfly themed wall tiles.",
    "A group of people standing around a table with food.",
]


def _cos_and_maxdiff(a: torch.Tensor, b: torch.Tensor):
    a32, b32 = a.float().flatten(), b.float().flatten()
    cos = torch.nn.functional.cosine_similarity(a32, b32, dim=0).item()
    maxd = (a32 - b32).abs().max().item()
    return cos, maxd


@torch.no_grad()
def main():
    device = "cuda"
    model, tok = load_qwen_lm(device=device)
    n_layers = len(model.model.layers)
    print(f"model: {model.config._name_or_path} | layers={n_layers} "
          f"| D={model.config.hidden_size} | dtype={next(model.parameters()).dtype}")

    for cap in CAPTIONS[:1] + CAPTIONS[1:2]:  # two captions is enough for the gate
        enc = tok(cap, return_tensors="pt").to(device)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        T = ids.shape[1]
        ref_logits, hs = forward_capture(model, ids, mask)
        print(f"\ncaption T={T}: {cap!r}")
        print(f"  hidden_states tuple len = {len(hs)} (expect {n_layers + 1})")

        for L in (6, 12, 18):
            H_L = hs[L]
            with LayerLInjector(model, L) as inj:
                inj.set(H_L[:, 1:, :], start_pos=1, prompt_len=T)
                id_logits, _ = forward_capture(model, ids, mask)
            cos_id, maxd_id = _cos_and_maxdiff(ref_logits, id_logits)

            # negative control: inject the WRONG layer's state (L+1)
            with LayerLInjector(model, L) as inj:
                inj.set(hs[L + 1][:, 1:, :], start_pos=1, prompt_len=T)
                wrong_logits, _ = forward_capture(model, ids, mask)
            cos_wr, maxd_wr = _cos_and_maxdiff(ref_logits, wrong_logits)

            verdict = "PASS" if (cos_id > 0.9999 and cos_wr < cos_id) else "FAIL"
            print(
                f"  L={L:2d}: identity cos={cos_id:.6f} maxΔ={maxd_id:.4f} | "
                f"wrong(L+1) cos={cos_wr:.6f} maxΔ={maxd_wr:.4f} | {verdict}"
            )


if __name__ == "__main__":
    main()
