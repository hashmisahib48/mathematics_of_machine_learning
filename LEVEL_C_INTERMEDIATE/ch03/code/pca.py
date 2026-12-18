"""Principal component analysis by the SVD, Algorithm 3.1."""
import numpy as np


def flip(Vt):                     # largest entry of every row positive
    i = np.argmax(np.abs(Vt), axis=1)
    return Vt * np.sign(Vt[np.arange(len(Vt)), i])[:, None]


class PCA:
    def __init__(self, n_components=None, whiten=False):
        self.n_components, self.whiten = n_components, whiten

    def fit(self, X):
        X = np.asarray(X, dtype=float); n = len(X)
        self.mean_ = X.mean(axis=0)
        U, d, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        lam = d ** 2 / (n - 1); ratio = lam / lam.sum()
        k = self.n_components or len(d)
        if k < 1:
            k = np.searchsorted(np.cumsum(ratio), k, side="right") + 1
        self.n_components_ = int(k)
        self.components_, self.singular_values_ = flip(Vt)[:k], d[:k]
        self.explained_variance_ = lam[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, X):
        Z = (np.asarray(X) - self.mean_) @ self.components_.T
        s = np.sqrt(self.explained_variance_) if self.whiten else 1.0
        return Z / s

    def inverse_transform(self, Z):
        s = np.sqrt(self.explained_variance_) if self.whiten else 1.0
        return (Z * s) @ self.components_ + self.mean_
