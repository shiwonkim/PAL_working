"""Stage 0 — token-anchor round-trip PoC (forward-only, no training).

A SEPARATE pipeline from the ReLATE/PAL alignment code. It tests whether the
relative-representation encoding R = psi(H, A) over FIXED token anchors A can be
inverted (Hhat = psi^{-1}(R, A)) and re-injected at layer L of the LLM so that
downstream behaviour matches the original H. See Stage0_spec.md.
"""
