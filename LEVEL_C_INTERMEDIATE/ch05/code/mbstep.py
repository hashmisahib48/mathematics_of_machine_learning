"""One mini-batch step: Steps 3-5 of Algorithm 5.2."""
import numpy as np
from kmtools import sqdist

def minibatch_step(B, C, N, rng, reassign, ratio):
    d = sqdist(B, C); lab = d.argmin(axis=1)
    for k in np.unique(lab):
        Bk = B[lab == k]
        C[k] = (C[k] * N[k] + Bk.sum(axis=0)) * (1 / (N[k] + len(Bk)))
        N[k] += len(Bk)
    low = N < ratio * N.max()
    if low.sum() > len(B) // 2:
        low[np.argsort(N)[len(B) // 2:]] = False
    if reassign and low.any():
        C[low] = B[rng.choice(len(B), low.sum(), replace=False)]
        N[low] = N[~low].min()
    return d[np.arange(len(B)), lab].sum()
