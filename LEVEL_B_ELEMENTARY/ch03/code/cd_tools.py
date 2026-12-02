"""Soft thresholding and the duality gap (Eqs. 3.2-7, 3.2-13 to 15)."""
import numpy as np


def soft_threshold(z, a):
    """S(z, a) = sign(z) max(|z| - a, 0)."""
    return np.sign(z) * max(abs(z) - a, 0.0)


def duality_gap(Xc, yc, w, r, alpha):
    """G = J(w) - D(v) for weights w with residuals r = yc - Xc w."""
    n = len(yc)
    m = np.abs(Xc.T @ r).max()
    theta = min(1.0, n * alpha / m) if m > 0 else 1.0
    v = theta * r                                  # feasible point
    J = (0.5 * (r @ r) + n * alpha * np.abs(w).sum()) / n
    D = (yc @ v - 0.5 * (v @ v)) / n
    return J - D
