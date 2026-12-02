"""Lasso fitted by cyclic coordinate descent (Algorithm 3.1)."""
import numpy as np
from cd_tools import soft_threshold, duality_gap


class Lasso:
    def __init__(self, alpha=1.0, fit_intercept=True,
                 max_iter=1000, tol=1e-4):
        self.alpha, self.fit_intercept = alpha, fit_intercept
        self.max_iter, self.tol = max_iter, tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, p = X.shape
        c = self.fit_intercept                          # Step 1
        x_mean = X.mean(axis=0) if c else np.zeros(p)
        y_mean = y.mean() if c else 0.0
        Xc, yc, a = X - x_mean, y - y_mean, self.alpha
        s = (Xc ** 2).sum(axis=0) / n                   # Step 2
        w, r = np.zeros(p), yc.copy()
        limit = self.tol * (yc @ yc) / n
        gap, k = duality_gap(Xc, yc, w, r, a), 0        # Step 3

        while gap > limit and k < self.max_iter:        # Step 4
            k += 1
            d_max = w_max = 0.0
            for j in np.flatnonzero(s):                 # Step 5
                rho = Xc[:, j] @ r / n + s[j] * w[j]
                new = soft_threshold(rho, a) / s[j]
                r -= (new - w[j]) * Xc[:, j]
                d_max = max(d_max, abs(new - w[j]))
                w[j] = new
                w_max = max(w_max, abs(new))
            if (w_max == 0 or d_max <= self.tol * w_max
                    or k == self.max_iter):             # Step 6
                gap = duality_gap(Xc, yc, w, r, a)
        self.coef_, self.n_iter_, self.dual_gap_ = w, k, gap
        self.intercept_ = y_mean - x_mean @ w           # Step 7
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_
