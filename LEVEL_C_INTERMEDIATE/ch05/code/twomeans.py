"""Lloyd's algorithm with K = 2, as each bisection runs it."""
import numpy as np
from kmtools import sqdist

def two_means(X, C, max_iter=300, tol=1e-4):
    lab = np.full(len(X), -1)
    for _ in range(max_iter):
        new = sqdist(X, C).argmin(axis=1)
        M = np.array([X[new == k].mean(axis=0) for k in (0, 1)])
        done = (new == lab).all() or ((M - C) ** 2).sum() <= tol
        lab, C = new, M
        if done: break
    lab = sqdist(X, C).argmin(axis=1)
    return lab, C, [((X[lab == k] - C[k]) ** 2).sum() for k in (0, 1)]
