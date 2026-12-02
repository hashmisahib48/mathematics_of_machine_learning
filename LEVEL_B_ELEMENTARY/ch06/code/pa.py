"""Online passive-aggressive learning: Algorithm 6.2."""
import numpy as np


def pa_step_size(loss, sq, C, kind):
    """tau of Eq. 6.2-14 (PA), 6.2-16 (PA-I) or 6.2-18 (PA-II)."""
    if kind == "pa":
        return loss / sq
    if kind == "pa1":
        return min(C, loss / sq)
    return loss / (sq + 1.0 / (2.0 * C))


def pa_fit(X, y, C=1.0, kind="pa1", epochs=1, w=None, b=0.0,
           fit_intercept=False):
    """Passes over (X, y) with labels -1, +1; returns w, b."""
    w = np.zeros(X.shape[1]) if w is None else w.copy()
    for epoch in range(epochs):
        for xi, yi in zip(X, y):
            loss = max(0.0, 1.0 - yi * (xi @ w + b))
            sq = xi @ xi
            if loss == 0.0 or sq == 0.0:
                continue                      # passive
            tau = pa_step_size(loss, sq, C, kind)
            w = w + tau * yi * xi             # aggressive
            if fit_intercept:
                b = b + tau * yi
    return w, b
