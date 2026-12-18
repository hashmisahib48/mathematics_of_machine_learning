"""LinearSVC, hinge loss: dual coordinate descent (Algorithm 8.1)."""
import numpy as np


class LinearSVC:
    def __init__(self, C=1.0, intercept_scaling=1.0, tol=1e-6,
                 max_iter=1000, random_state=0):
        self.C, self.intercept_scaling = C, intercept_scaling
        self.tol, self.max_iter = tol, max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        Xt = np.c_[X, np.full(len(s), self.intercept_scaling)]
        a, w = np.zeros(len(s)), np.zeros(Xt.shape[1])
        Qd = (Xt ** 2).sum(axis=1)                   # Q_ii, Eq. 8.2-16
        rng = np.random.default_rng(self.random_state)
        for it in range(1, self.max_iter + 1):
            change = 0.0
            for i in rng.permutation(len(s)):
                G = s[i] * (w @ Xt[i]) - 1           # Eq. 8.2-16
                new = min(max(a[i] - G / Qd[i], 0.0), self.C)
                w += (new - a[i]) * s[i] * Xt[i]      # Eq. 8.2-17
                change, a[i] = max(change, abs(new - a[i])), new
            if change < self.tol * self.C:
                break
        self.n_iter_, self.alpha_ = it, a
        self.coef_ = w[None, :-1]
        self.intercept_ = np.array([w[-1] * self.intercept_scaling])
        return self

    def decision_function(self, X):
        return X @ self.coef_[0] + self.intercept_[0]
