"""Kernel ridge regression in dual form, Algorithm 10.1."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

def kernel(A, B, kind, gamma, degree, coef0):
    if kind == "linear":
        return A @ B.T
    if kind == "poly":
        return (gamma * A @ B.T + coef0) ** degree
    if kind == "laplacian":
        return np.exp(-gamma * np.abs(A[:, None] - B[None]).sum(2))
    D2 = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(D2, 0))          # "rbf"

class KernelRidge:
    def __init__(self, alpha=1.0, kernel="linear", gamma=None,
                 degree=3, coef0=1):
        self.alpha, self.kernel, self.gamma = alpha, kernel, gamma
        self.degree, self.coef0 = degree, coef0

    def _k(self, A, B):
        g = 1 / A.shape[1] if self.gamma is None else self.gamma
        return kernel(A, B, self.kernel, g, self.degree, self.coef0)

    def fit(self, X, y):
        self.X_fit_ = np.asarray(X, dtype=float)
        K = self._k(self.X_fit_, self.X_fit_)
        K[np.diag_indices_from(K)] += self.alpha       # K + lambda I
        self.dual_coef_ = cho_solve(cho_factor(K), np.asarray(y))
        return self

    def predict(self, X):
        Kx = self._k(np.asarray(X, dtype=float), self.X_fit_)
        return Kx @ self.dual_coef_
