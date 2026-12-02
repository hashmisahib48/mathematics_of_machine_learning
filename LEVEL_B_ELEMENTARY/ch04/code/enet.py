"""ElasticNet class and enet_path function (Algorithms 4.1, 4.2)."""
import numpy as np
from cd import coordinate_descent

class ElasticNet:
    def __init__(self, alpha=1.0, l1_ratio=0.5, fit_intercept=True,
                 tol=1e-4, max_iter=1000):
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.fit_intercept = fit_intercept
        self.tol, self.max_iter = tol, max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        xm = X.mean(axis=0) * self.fit_intercept       # Step 1
        ym = y.mean() * self.fit_intercept
        l1 = self.alpha * self.l1_ratio                 # Eq. 4.2-2
        l2 = self.alpha * (1 - self.l1_ratio)
        w = np.zeros(X.shape[1])
        w, self.dual_gap_, self.n_iter_ = coordinate_descent(
            X - xm, y - ym, w, l1, l2, self.tol, self.max_iter)
        self.coef_ = w
        self.intercept_ = ym - xm @ w                   # Step 9
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

def enet_path(X, y, l1_ratio=0.5, eps=1e-3, alphas=100, tol=1e-4):
    """Path on centered X, y, largest alpha first (Algorithm 4.2)."""
    n, p = X.shape
    a_max = np.abs(X.T @ y).max() / (n * l1_ratio)     # Eq. 4.2-13
    alphas = np.geomspace(a_max, a_max * eps, alphas)  # Eq. 4.2-14
    coefs, w, iters = np.zeros((p, len(alphas))), np.zeros(p), []
    for k, a in enumerate(alphas):                     # warm start
        w, gap, it = coordinate_descent(
            X, y, w, a * l1_ratio, a * (1 - l1_ratio), tol)
        coefs[:, k] = w
        iters.append(it)
    return alphas, coefs, iters
