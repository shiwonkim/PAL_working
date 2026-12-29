"""Stage 0 §2 — token pool collection, pool statistics, and anchor building.

Shared by the round-trip scripts. Minimal for now: random_token anchors +
ZCA stats. kmeans / token_mean / caption_last + the full exclusion/balance
pipeline (§2.2, §2.4) come with the anchor-method sweep.
"""

from __future__ import annotations

import torch

from src.stage0.model_io import forward_capture


@torch.no_grad()
def collect_pool_states(model, tok, caps, L, bs=64, exclude_pos0=True, device="cuda"):
    """-> (N, D) layer-L token states, position 0 (sink) and pad excluded."""
    chunks = []
    for i in range(0, len(caps), bs):
        enc = tok(caps[i : i + bs], return_tensors="pt", padding=True).to(device)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        H = hs[L].float()
        m = enc["attention_mask"].bool()
        if exclude_pos0:
            m[:, 0] = False  # right padding -> index 0 is the first real token
        chunks.append(H[m])
    return torch.cat(chunks, 0)


def fit_stats(X, eps=0.01):
    """ZCA whitening fit on pool states. -> (mu, W=Sigma_s^{-1/2}, W_inv)."""
    mu = X.mean(0)
    Xc = X - mu
    C = (Xc.t() @ Xc) / (Xc.shape[0] - 1)
    C = (1 - eps) * C + eps * (C.trace() / C.shape[0]) * torch.eye(
        C.shape[0], device=C.device, dtype=C.dtype
    )
    lam, U = torch.linalg.eigh(C)
    lam = lam.clamp(min=0)
    W = U @ torch.diag(lam.rsqrt()) @ U.t()
    W_inv = U @ torch.diag(lam.sqrt()) @ U.t()
    return mu, W, W_inv


def build_anchors(pool, method="random_token", K=1792, seed=0):
    """-> A (K, D) raw-space anchors. Only random_token for now (tensor pool)."""
    if method == "random_token":
        g = torch.Generator(device=pool.device).manual_seed(seed)
        idx = torch.randperm(pool.shape[0], generator=g, device=pool.device)[:K]
        return pool[idx].clone()
    raise NotImplementedError(method)


@torch.no_grad()
def collect_pool_full(
    model, tok, caps, L, bs=64, device="cuda", norm_drop=0.005, balance_cap=None
):
    """Rich pool for the anchor-method sweep (§2.2, §2.4). Returns dict:
      states (N, D), token_ids (N,), last (M, D) last real token per caption.
    Excludes position 0 (sink) + pad, then drops the top ``norm_drop`` by L2 norm
    (residual sinks/outliers), then optionally caps rows per token_id (freq balance).
    """
    states, tids, last = [], [], []
    for i in range(0, len(caps), bs):
        enc = tok(caps[i : i + bs], return_tensors="pt", padding=True).to(device)
        _, hs = forward_capture(model, enc["input_ids"], enc["attention_mask"])
        H = hs[L].float()
        am = enc["attention_mask"]
        for b in range(H.shape[0]):
            v = int(am[b].sum())
            if v < 2:
                continue
            states.append(H[b, 1:v])            # drop pos0 (right padding)
            tids.append(enc["input_ids"][b, 1:v])
            last.append(H[b, v - 1])            # last real token
    states = torch.cat(states, 0)
    tids = torch.cat(tids, 0)
    last = torch.stack(last, 0)
    if norm_drop and norm_drop > 0:
        nrm = states.norm(dim=-1)
        thr = torch.quantile(nrm.float(), 1 - norm_drop)
        keep = nrm <= thr
        states, tids = states[keep], tids[keep]
    if balance_cap:
        g = torch.Generator(device=states.device).manual_seed(0)
        order = torch.randperm(len(tids), generator=g, device=states.device)
        cnt, keep = {}, []
        for j in order.tolist():
            t = int(tids[j])
            if cnt.get(t, 0) < balance_cap:
                keep.append(j)
                cnt[t] = cnt.get(t, 0) + 1
        keep = torch.tensor(sorted(keep), device=states.device)
        states, tids = states[keep], tids[keep]
    return {"states": states, "token_ids": tids, "last": last}


def build_anchor_set(pool, method, K=1792, seed=0):
    """Raw-space anchors from a collect_pool_full dict. kmeans is psi-coupled and
    lives in table1 (it clusters in the preprocessed space)."""
    st = pool["states"]
    g = torch.Generator(device=st.device).manual_seed(seed)
    if method == "random_token":
        return st[torch.randperm(len(st), generator=g, device=st.device)[:K]].clone()
    if method == "caption_last":
        lst = pool["last"]
        return lst[torch.randperm(len(lst), generator=g, device=lst.device)[:K]].clone()
    if method == "token_mean":
        tids = pool["token_ids"]
        uniq = tids.unique()
        return torch.stack([st[tids == t].mean(0) for t in uniq])  # K = #unique
    raise NotImplementedError(method)
