"""A binary SGD classifier: Algorithm 6.1 with an L2 penalty."""
import numpy as np


def loss_and_slope(loss, m):
    """L(m) and L'(m) of Eqs. 6.2-2 and 6.2-3."""
    if loss == "hinge":
        return max(0.0, 1.0 - m), (-1.0 if m <= 1.0 else 0.0)
    return np.logaddexp(0.0, -m), -1.0 / (1.0 + np.exp(m))


class SGDClassifier:
    def __init__(self, loss="hinge", alpha=1e-4,
                 learning_rate="optimal", eta0=0.01, max_iter=1000,
                 tol=1e-3, n_iter_no_change=5):
        self.loss, self.alpha, self.eta0 = loss, alpha, eta0
        self.learning_rate, self.max_iter = learning_rate, max_iter
        self.tol, self.n_iter_no_change = tol, n_iter_no_change

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        a, n = self.alpha, len(s)
        w, b, t = np.zeros(X.shape[1]), 0.0, 1
        t0, best, bad = a ** -0.75, np.inf, 0

        for epoch in range(self.max_iter):
            obj = 0.0
            for xi, yi in zip(X, s):
                m = yi * (xi @ w + b)
                eta = self.eta0
                if self.learning_rate == "optimal":
                    eta = 1.0 / (a * (t0 + t - 1))
                L, dL = loss_and_slope(self.loss, m)
                obj += L + 0.5 * a * (w @ w)
                w = max(0.0, 1.0 - eta * a) * w - eta * dL * yi * xi
                b, t = b - eta * dL * yi, t + 1
            if self.tol is not None:
                bad = bad + 1 if obj / n > best - self.tol else 0
                best = min(best, obj / n)
                if bad >= self.n_iter_no_change:
                    break

        self.coef_, self.intercept_ = w, b
        self.n_iter_, self.t_ = epoch + 1, t
        return self
    def decision_function(self, X):
        return X @ self.coef_ + self.intercept_
    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0) * 1]
    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])
