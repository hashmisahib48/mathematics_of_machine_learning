"""Squared distances and greedy k-means++ seeding (Algorithm 5.1)."""
import numpy as np

def sqdist(X, C):                      # squared distances, n x K
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)

def kmeans_plusplus(X, n_clusters, rng, n_local_trials=None):
    n = len(X)
    L = n_local_trials or 2 + int(np.log(n_clusters))
    idx = [rng.choice(n, p=np.full(n, 1 / n))]
    d2 = sqdist(X, X[idx])[:, 0]
    for c in range(1, n_clusters):
        u = rng.uniform(size=L) * d2.sum()
        cand = np.minimum(np.searchsorted(np.cumsum(d2), u), n - 1)
        D = np.minimum(d2, sqdist(X, X[cand]).T)
        best = np.argmin(D.sum(axis=1))
        d2 = D[best]
        idx.append(cand[best])
    return X[idx], np.array(idx)
