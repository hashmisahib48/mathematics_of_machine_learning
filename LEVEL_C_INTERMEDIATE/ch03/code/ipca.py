"""Incremental PCA (Eq. 3.2-13) and truncated SVD (Eq. 3.2-14)."""
import numpy as np
from scipy.sparse.linalg import svds
from pca import PCA, flip

class IncrementalPCA(PCA):              # n_components, whiten
    def partial_fit(self, X):
        X = np.asarray(X, dtype=float); m = len(X); mb = X.mean(axis=0)
        n0 = getattr(self, "n_samples_seen_", 0); n = n0 + m; M = X - mb
        if n0 > 0:
            c = np.sqrt(n0 * m / n) * (self.mean_ - mb)
            old = self.singular_values_[:, None] * self.components_
            M = np.vstack([old, M, c])
            mb = (n0 * self.mean_ + m * mb) / n
        U, d, Vt = np.linalg.svd(M, full_matrices=False)
        k = self.n_components or min(M.shape)
        self.mean_, self.n_samples_seen_ = mb, n
        self.components_, self.singular_values_ = flip(Vt)[:k], d[:k]
        self.explained_variance_ = d[:k] ** 2 / (n - 1)
        return self

class TruncatedSVD:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit_transform(self, X):         # dense or sparse, not centered
        U, d, Vt = svds(X, k=self.n_components, random_state=0)
        self.singular_values_ = d[::-1]
        self.components_ = flip(Vt[::-1])
        Z = X @ self.components_.T
        self.explained_variance_ = Z.var(axis=0)
        return Z
