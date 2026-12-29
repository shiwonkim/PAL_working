"""Stage 0 quick numerical round-trip check (scratch validation, small pool).

Not the full §5 harness — a fast end-to-end sanity pass to confirm the psi ->
pinv -> inject path reconstructs layer-L states. Builds random_token anchors at
L=12 from a small COCO pool, then for held-out captions measures
cos(Hhat, H_L) per psi mode and the injected-logit agreement vs the clean run.

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.roundtrip_quick
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.stage0.model_io import LayerLInjector, forward_capture, load_qwen_lm
from src.stage0.psi import MODES, Psi

L = 12
N_POOL = 2000
N_HELD = 60
K = 1792
EPS = 0.01
DEVICE = "cuda"
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"


@torch.no_grad()
def collect_pool_states(model, tok, caps, bs=64):
    """-> (N, D) token states at layer L, excluding position 0 (sink) and pad."""
    chunks = []
    for i in range(0, len(caps), bs):
        enc = tok(caps[i : i + bs], return_tensors="pt", padding=True).to(DEVICE)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        H = hs[L].float()
        m = enc["attention_mask"].bool()
        m[:, 0] = False  # drop position 0 (right padding -> index 0 is first token)
        chunks.append(H[m])
    return torch.cat(chunks, 0)


def fit_stats(X, eps=EPS):
    mu = X.mean(0)
    Xc = X - mu
    C = (Xc.t() @ Xc) / (Xc.shape[0] - 1)
    C = (1 - eps) * C + eps * (C.trace() / C.shape[0]) * torch.eye(C.shape[0], device=C.device)
    lam, U = torch.linalg.eigh(C)
    lam = lam.clamp(min=0)
    W = U @ torch.diag(lam.rsqrt()) @ U.t()
    W_inv = U @ torch.diag(lam.sqrt()) @ U.t()
    return mu, W, W_inv


@torch.no_grad()
def main():
    model, tok = load_qwen_lm(DEVICE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    caps = df["captions"].tolist()
    pool_caps, held_caps = caps[:N_POOL], caps[N_POOL + 1000 : N_POOL + 1000 + N_HELD]

    pool = collect_pool_states(model, tok, pool_caps)
    print(f"pool states: {tuple(pool.shape)} (L={L}, pos0 excluded)")
    mu, W, W_inv = fit_stats(pool)

    g = torch.Generator(device=pool.device).manual_seed(0)
    perm = torch.randperm(pool.shape[0], generator=g, device=pool.device)

    # pre-fetch held-out states once
    held = []
    for cap in held_caps:
        enc = tok(cap, return_tensors="pt").to(DEVICE)
        ref_logits, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        held.append((enc["input_ids"], enc["attention_mask"], ref_logits, hs[L][0].float()))

    # three conditions: trivial (K>=D, oracle) -> differentiating (K>=D mean; K<D mean)
    conditions = [
        ("K=1792 oracle", 1792, "oracle"),
        ("K=1792 mean  ", 1792, "mean"),
        ("K=512  mean  ", 512, "mean"),
    ]
    for label, Kc, cos_norm in conditions:
        A = pool[perm[:Kc]].clone()
        psis = {m: Psi(m, A, mu, W, W_inv) for m in MODES}
        mean_norm = {}
        for m in [x for x in MODES if x != "wip"]:
            _, pn = psis[m].encode(pool)
            mean_norm[m] = pn.mean()
        recon = {m: [] for m in MODES}
        inj = {m: [] for m in MODES}
        for ids, msk, ref_logits, H in held:
            for m, psi in psis.items():
                r, pn = psi.encode(H)
                norm = "none" if m == "wip" else cos_norm
                Hhat = psi.decode(r, norm=norm, pre_norm=pn, mean_norm=mean_norm.get(m))
                recon[m].append(
                    F.cosine_similarity(Hhat[1:].float(), H[1:].float(), dim=-1).mean().item()
                )
                Hfull = H.clone()
                Hfull[1:] = Hhat[1:].float()
                with LayerLInjector(model, L) as hook:
                    hook.set(
                        Hfull.unsqueeze(0)[:, 1:, :].to(next(model.parameters()).dtype),
                        start_pos=1, prompt_len=ids.shape[1],
                    )
                    logits2, _ = forward_capture(model, ids, msk)
                inj[m].append(
                    F.cosine_similarity(ref_logits.float().flatten(), logits2.float().flatten(), dim=0).item()
                )
        print(f"\n[{label}]  cos(Hhat,H_L) / inject-logit cos  (L={L}, {len(held)} caps):")
        for m in MODES:
            print(f"  {m:8s}  {sum(recon[m])/len(recon[m]):.4f} / {sum(inj[m])/len(inj[m]):.4f}")


if __name__ == "__main__":
    main()
