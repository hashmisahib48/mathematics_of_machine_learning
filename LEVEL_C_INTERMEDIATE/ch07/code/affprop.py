"""Affinity propagation (Algorithm 7.2) with scikit-learn's names."""
import numpy as np
from messages import update, exemplars

class AffinityPropagation:
    def __init__(self, damping=0.5, max_iter=200, convergence_iter=15,
                 preference=None, random_state=None):
        self.damping, self.max_iter = damping, max_iter
        self.convergence_iter = convergence_iter
        self.preference, self.random_state = preference, random_state

    def fit(self, X):
        X = np.asarray(X, dtype=float); n = len(X)
        q = np.einsum("ij,ij->i", X, X)       # squared norms
        D = np.maximum(-2 * (X @ X.T) + q[:, None] + q[None, :], 0)
        np.fill_diagonal(D, 0); S = self.affinity_matrix_ = -D
        p = np.median(S) if self.preference is None else self.preference
        S = S.copy(); np.fill_diagonal(S, p)  # s(k,k) = preference
        rng = np.random.RandomState(self.random_state)
        S += (np.finfo(float).eps * S + np.finfo(float).tiny * 100) \
            * rng.standard_normal((n, n))     # breaks ties
        R, A, hist = np.zeros((n, n)), np.zeros((n, n)), []
        for it in range(self.max_iter):
            R, A = update(S, R, A, self.damping)
            hist.append(np.diag(A) + np.diag(R) > 0)
            T = self.convergence_iter; E = np.array(hist[-T:])
            if it >= T and (E == E[0]).all() and E[0].any():
                break                         # T rounds unchanged
        self.n_iter_ = it + 1
        I, self.labels_ = exemplars(S, hist[-1])
        self.cluster_centers_indices_, self.cluster_centers_ = I, X[I]
        return self

    def predict(self, X):                     # nearest exemplar
        d = np.asarray(X)[:, None] - self.cluster_centers_
        return (d ** 2).sum(-1).argmin(1)
