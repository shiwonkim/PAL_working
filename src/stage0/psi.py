"""Stage 0 §3-§4 — relative encoding psi and its pinv inverse.

Given a fixed anchor matrix ``A`` (K x D, raw state space) and pool statistics
``mu`` (D,), ``W = Sigma_s^{-1/2}`` (D x D ZCA), ``W_inv`` (D x D), four psi
variants map a state ``z`` to relative coords ``r = psi(z, A)`` (K,) and invert
back with the Moore-Penrose pseudoinverse of the preprocessed anchor matrix.

    raw_cos : z~=norm(z),       a~=norm(a)        r=<z~,a~>
    cen_cos : z~=norm(z-mu),    a~=norm(a-mu)     r=<z~,a~>
    w_cos   : z~=norm(W(z-mu)), a~=norm(W(a-mu))  r=<z~,a~>
    wip     : z~=W(z-mu),       a~=W(a-mu)        r=<z~,a~>   (exact inverse)

Inverse (pinv of the preprocessed anchor matrix A~, K>=D for exactness):
    wip     : z~hat = A~^+ r ; zhat = mu + W_inv @ z~hat        (exact)
    cosine  : d = A~^+ r (direction only) ; zhat uses a restored norm n
              raw_cos: n*dhat ; cen_cos: mu+n*dhat ; w_cos: mu+W_inv(n*dhat)
              n in {oracle=||z~||, mean=pool avg ||z~||, none=1}
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

COSINE_MODES = ("raw_cos", "cen_cos", "w_cos")
MODES = COSINE_MODES + ("wip",)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-8)


class Psi:
    """Holds (A, mu, W, W_inv) and precomputes the preprocessed anchor matrix
    A~ and its pinv for one ``mode``. All math in fp32."""

    def __init__(self, mode, A, mu, W=None, W_inv=None, rcond=1e-6):
        assert mode in MODES, mode
        self.mode = mode
        self.A = A.float()                       # (K, D) raw anchors
        self.mu = mu.float()                     # (D,)
        self.W = None if W is None else W.float()      # (D, D)
        self.W_inv = None if W_inv is None else W_inv.float()
        self.rcond = rcond

        self.A_tilde = self._preprocess_anchors()      # (K, D)
        # pinv of A~ : (D, K). CPU fp64 for stability, cached on A's device.
        self.A_pinv = (
            torch.linalg.pinv(self.A_tilde.double().cpu(), rcond=rcond)
            .float()
            .to(self.A.device)
        )

    def _preprocess_anchors(self) -> torch.Tensor:
        a = self.A
        if self.mode == "raw_cos":
            return _normalize(a)
        if self.mode == "cen_cos":
            return _normalize(a - self.mu)
        if self.mode == "w_cos":
            return _normalize((a - self.mu) @ self.W.t())
        # wip
        return (a - self.mu) @ self.W.t()

    def _preprocess_state(self, z: torch.Tensor):
        """Return (z_tilde, pre_norm) where pre_norm is ||z_tilde|| BEFORE the
        final cosine normalization (used as the 'oracle' norm for inversion).
        For wip z_tilde is already un-normalized; pre_norm unused."""
        z = z.float()
        if self.mode == "raw_cos":
            v = z
        elif self.mode == "cen_cos":
            v = z - self.mu
        elif self.mode == "w_cos":
            v = (z - self.mu) @ self.W.t()
        else:  # wip
            v = (z - self.mu) @ self.W.t()
            return v, None
        n = v.norm(dim=-1, keepdim=True)
        return _normalize(v), n

    def encode(self, z: torch.Tensor):
        """z (..., D) -> r (..., K). Also returns pre_norm for oracle inversion."""
        z_tilde, pre_norm = self._preprocess_state(z)
        r = z_tilde @ self.A_tilde.t()
        return r, pre_norm

    def decode(self, r: torch.Tensor, norm="oracle", pre_norm=None, mean_norm=None):
        """r (..., K) -> zhat (..., D). ``norm`` picks the norm restoration for
        cosine modes (ignored for wip)."""
        z_tilde_hat = r @ self.A_pinv.t()          # (..., D)
        if self.mode == "wip":
            return self.mu + z_tilde_hat @ self.W_inv.t()
        d_hat = _normalize(z_tilde_hat)
        if norm == "oracle":
            assert pre_norm is not None
            n = pre_norm
        elif norm == "mean":
            assert mean_norm is not None
            n = mean_norm
        else:  # none
            n = 1.0
        v = n * d_hat
        if self.mode == "raw_cos":
            return v
        if self.mode == "cen_cos":
            return self.mu + v
        # w_cos
        return self.mu + v @ self.W_inv.t()
