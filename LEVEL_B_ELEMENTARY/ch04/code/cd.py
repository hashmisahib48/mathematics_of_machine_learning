"""Coordinate descent for the elastic net (Algorithm 4.1)."""
import numpy as np

def soft(z, t):
    """Soft-threshold operator S(z, t) of Chapter 3."""
    return np.sign(z) * max(abs(z) - t, 0.0)

def dual_gap(X, y, w, e, l1, l2):
    """Duality gap of Eq. 4.2-12 (lasso gap on augmented data)."""
    n = len(y)
    q = X.T @ e / n - l2 * w
    qmax = np.abs(q).max()
    s = min(1.0, l1 / qmax) if qmax > 0 else 1.0
    ee = e @ e / n + l2 * (w @ w)
    primal = 0.5 * ee + l1 * np.abs(w).sum()
    dual = s * (e @ y) / n - 0.5 * s * s * ee
    return primal - dual

def coordinate_descent(X, y, w, l1, l2, tol=1e-4, max_iter=1000):
    n, p = X.shape
    v = (X ** 2).sum(axis=0) / n                 # Step 2
    e = y - X @ w                                # Step 3
    for it in range(1, max_iter + 1):            # Step 4
        dmax = wmax = 0.0
        for j in range(p):
            z = X[:, j] @ e / n + v[j] * w[j]    # Step 5
            new = soft(z, l1) / (v[j] + l2)      # Step 6
            e -= X[:, j] * (new - w[j])          # Step 7
            dmax = max(dmax, abs(new - w[j]))
            w[j] = new
            wmax = max(wmax, abs(new))
        if wmax == 0.0 or dmax <= tol * wmax:    # Step 8
            g = dual_gap(X, y, w, e, l1, l2)
            if g <= tol * (y @ y) / n:
                return w, g, it
    return w, dual_gap(X, y, w, e, l1, l2), max_iter
