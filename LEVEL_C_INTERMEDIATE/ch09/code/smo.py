"""Kernels and SMO for the dual of libsvm (Algorithm 9.1)."""
import numpy as np

def kernel(A, B, kind="rbf", gamma=1.0, coef0=0.0, degree=3):
    G = A @ B.T
    if kind == "linear":
        return G
    if kind == "poly":
        return (gamma * G + coef0) ** degree
    if kind == "sigmoid":
        return np.tanh(gamma * G + coef0)
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * G
    return np.exp(-gamma * np.maximum(d2, 0.0))

def smo(K, p, y, C, tol=1e-3, max_iter=10**6):
    a, G, Kd = np.zeros(len(p)), p.astype(float), np.diag(K)
    for it in range(max_iter):
        v = -y * G
        up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))
        low = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))
        i = np.flatnonzero(up)[np.argmax(v[up])]
        if v[i] - v[low].min() < tol:
            break
        b = v[i] - v
        q = np.maximum(Kd[i] + Kd - 2 * K[i], 1e-12)
        ok = np.flatnonzero(low & (b > 0))
        j = ok[np.argmax(b[ok] ** 2 / q[ok])]
        t = min(b[j] / q[j], C - a[i] if y[i] > 0 else a[i],
                a[j] if y[j] > 0 else C - a[j])
        a[i], a[j] = a[i] + y[i] * t, a[j] - y[j] * t
        G += t * y * (K[:, i] - K[:, j])
    free = (a > 0) & (a < C)
    r = -v[free].mean() if free.any() else -(v[i] + v[low].min()) / 2
    return a, -r, it
