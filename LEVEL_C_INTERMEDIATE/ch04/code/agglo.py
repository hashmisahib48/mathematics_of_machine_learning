"""Agglomerative clustering by the Lance-Williams update (Alg. 4.1)."""
import numpy as np

class AgglomerativeClustering:
    def __init__(self, n_clusters=2, linkage="ward"):
        self.n_clusters, self.linkage = n_clusters, linkage

    def _coef(self, ni, nj, nk):
        L, T = self.linkage, ni + nj + nk
        if L == "single": return 0.5, 0.5, 0.0, -0.5
        if L == "complete": return 0.5, 0.5, 0.0, 0.5
        if L == "average": return ni / (ni + nj), nj / (ni + nj), 0, 0
        return (ni + nk) / T, (nj + nk) / T, -nk / T, 0.0

    def fit(self, X):
        X = np.asarray(X, float); n = len(X)
        D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
        if self.linkage != "ward": D = np.sqrt(D)
        np.fill_diagonal(D, np.inf)
        size, node, kids, h = np.ones(n), np.arange(n), [], []
        for s in range(n - 1):
            i, j = sorted(np.unravel_index(np.argmin(D), D.shape))
            kids.append(sorted([node[i], node[j]])); h.append(D[i, j])
            k = np.flatnonzero(np.isfinite(D[i]) & (np.arange(n) != j))
            ai, aj, b, g = self._coef(size[i], size[j], size[k])
            a, c = D[i, k], D[j, k]
            D[i, k] = D[k, i] = ai*a + aj*c + b*h[-1] + g*abs(a - c)
            D[j, :] = D[:, j] = np.inf
            size[i] += size[j]; node[i] = n + s
        self.children_, h = np.array(kids), np.array(h)
        self.distances_ = np.sqrt(h) if self.linkage == "ward" else h
        lab, rep = np.arange(n), list(range(n))
        for a, b in self.children_[:n - self.n_clusters]:
            lab[lab == rep[b]] = rep[a]; rep.append(rep[a])
        self.labels_ = np.unique(lab, return_inverse=True)[1]
        return self
