"""Stage 0 §2.7 — anchor diagnostics (Table 1, no generation).

For each anchor method x psi: condition number + effective rank of the
preprocessed anchor matrix, held-out coverage, r-discriminability (pairwise
cosine of held-out tokens' relative coords — near 1 = the "all r_t alike"
failure), and token-id retrieval (does a token's r recover its own token id?).

Key question: does caption_last (sample-level anchor) collapse r-discriminability
while token-level methods keep it separable? (ties the alignment granularity
finding to inversion.)

Run: CUDA_VISIBLE_DEVICES=0 python -m src.stage0.table1
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

from src.stage0.anchors import build_anchor_set, collect_pool_full, fit_stats
from src.stage0.model_io import forward_capture, load_qwen_lm

L = int(os.environ.get("STAGE0_L", "12"))
N_POOL = 2000
N_HELD = 120
K = 1792
DEVICE = "cuda"
MODES = ["raw_cos", "cen_cos", "w_cos", "wip"]
METHODS = ["random_token", "kmeans", "token_mean", "caption_last"]
CACHE = "results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"


def preprocess(z, mode, mu, W):
    if mode == "raw_cos":
        v = z
    elif mode == "cen_cos":
        v = z - mu
    elif mode == "w_cos":
        v = (z - mu) @ W.t()
    else:  # wip (no final normalize)
        return (z - mu) @ W.t()
    return F.normalize(v, dim=-1)


def kmeans_anchors(z_pool_tilde, K, mode, seed=0):
    """Cluster in the preprocessed space -> centroids = A-tilde. Spherical
    (renormalize centroids) for cosine modes."""
    X = z_pool_tilde.cpu().numpy()
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, n_init=3, max_iter=100,
                         batch_size=2048)
    km.fit(X)
    C = torch.tensor(km.cluster_centers_, device=z_pool_tilde.device, dtype=torch.float32)
    if mode != "wip":
        C = F.normalize(C, dim=-1)
    return C


def cond_effrank(A_tilde):
    s = torch.linalg.svdvals(A_tilde.double())
    cond = (s.max() / s.clamp(min=1e-12).min()).item()
    p = s / s.sum()
    eff = torch.exp(-(p * (p.clamp(min=1e-12)).log()).sum()).item()
    return cond, eff


@torch.no_grad()
def collect_held(model, tok, caps, L, device):
    """Held-out tokens: states (M,D) + token_ids (M,), pos0 excluded."""
    st, ti = [], []
    enc_all = tok(caps, return_tensors="pt", padding=True).to(device)
    for i in range(0, len(caps), 64):
        enc = {k: v[i : i + 64] for k, v in enc_all.items()}
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        H = hs[L].float()
        am = enc["attention_mask"]
        for b in range(H.shape[0]):
            v = int(am[b].sum())
            if v < 2:
                continue
            st.append(H[b, 1:v])
            ti.append(enc["input_ids"][b, 1:v])
    return torch.cat(st, 0), torch.cat(ti, 0)


@torch.no_grad()
def main():
    model, tok = load_qwen_lm(DEVICE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    df = torch.load(CACHE, mmap=True, weights_only=False)["dataframe"]
    pool_caps = df["captions"].tolist()[:N_POOL]
    held_caps = df["captions"].tolist()[50000 : 50000 + N_HELD]

    pool = collect_pool_full(model, tok, pool_caps, L, norm_drop=0.005, balance_cap=200)
    mu, W, W_inv = fit_stats(pool["states"])
    held_st, held_id = collect_held(model, tok, held_caps, L, DEVICE)
    print(f"L={L} K={K} pool_tok={pool['states'].shape[0]} "
          f"uniq_tok={pool['token_ids'].unique().numel()} held_tok={held_st.shape[0]}")

    # raw-space anchors (same across modes) for non-kmeans
    raw_A = {m: build_anchor_set(pool, m, K) for m in METHODS if m != "kmeans"}

    # retrieval DB: subsample pool tokens
    g = torch.Generator(device=DEVICE).manual_seed(1)
    db_idx = torch.randperm(pool["states"].shape[0], generator=g, device=DEVICE)[:3000]
    db_st, db_id = pool["states"][db_idx], pool["token_ids"][db_idx]
    hs_idx = torch.randperm(held_st.shape[0], generator=g, device=DEVICE)[:400]
    q_st, q_id = held_st[hs_idx], held_id[hs_idx]

    print(f"\n{'method':13s} {'psi':8s}  cond     effRk  cover  r-discrim  tokRetr@1/@5")
    for method in METHODS:
        for mode in MODES:
            ztil = preprocess(held_st, mode, mu, W)
            if method == "kmeans":
                zpool = preprocess(pool["states"], mode, mu, W)
                Atil = kmeans_anchors(zpool, K, mode)
                kk = Atil.shape[0]
            else:
                Atil = preprocess(raw_A[method], mode, mu, W)
                kk = Atil.shape[0]
            cond, eff = cond_effrank(Atil)
            # coverage: nearest-anchor cosine in psi-space
            An = F.normalize(Atil, dim=-1)
            zn = F.normalize(ztil, dim=-1)
            cover = (zn @ An.t()).max(dim=1).values.mean().item()
            # r-discriminability: pairwise cosine of held r vectors
            r = ztil @ Atil.t()
            rs = F.normalize(r[hs_idx], dim=-1)
            G = rs @ rs.t()
            off = G[~torch.eye(len(rs), dtype=torch.bool, device=G.device)]
            rdisc = off.mean().item()
            # token-id retrieval via r-space cosine
            rq = F.normalize(preprocess(q_st, mode, mu, W) @ Atil.t(), dim=-1)
            rdb = F.normalize(preprocess(db_st, mode, mu, W) @ Atil.t(), dim=-1)
            sim = rq @ rdb.t()
            top5 = sim.topk(5, dim=1).indices
            hit1 = (db_id[top5[:, 0]] == q_id).float().mean().item()
            hit5 = (db_id[top5] == q_id.unsqueeze(1)).any(1).float().mean().item()
            tag = f"(K={kk})" if method == "token_mean" else ""
            print(f"{method:13s} {mode:8s}  {cond:7.1f}  {eff:5.0f}  {cover:.3f}  "
                  f"{rdisc:+.3f}     {100*hit1:4.1f}/{100*hit5:4.1f} {tag}")
        print()
    print("read: r-discrim near +1 = anchors can't separate tokens (failure). "
          "caption_last expected worst; whitened/token methods best.")


if __name__ == "__main__":
    main()
