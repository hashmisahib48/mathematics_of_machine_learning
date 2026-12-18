"""Kernel SVC on the SMO solver of Listing 9.1."""
import numpy as np
from smo import kernel, smo


class SVC:
    def __init__(self, C=1.0, kernel="rbf", gamma="scale", coef0=0.0,
                 degree=3, tol=1e-3):
        self.C, self.kernel, self.gamma = C, kernel, gamma
        self.coef0, self.degree, self.tol = coef0, degree, tol

    def _fit(self, X, p, s, m):
        g = self.gamma
        self.gamma_ = 1 / (X.shape[1] * X.var()) if g == "scale" else g
        self.kp_ = (self.kernel, self.gamma_, self.coef0, self.degree)
        K = np.tile(kernel(X, X, *self.kp_), (m, m))
        a, b, self.n_iter_ = smo(K, p, s, self.C, self.tol)
        c = (s * a).reshape(m, -1).sum(axis=0)
        sv = np.flatnonzero(c)
        sv = sv[np.argsort(c[sv] > 0, kind="stable")] if m == 1 else sv
        self.support_, self.support_vectors_ = sv, X[sv]
        self.dual_coef_, self.intercept_ = c[sv][None], np.array([b])
        return self

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        return self._fit(X, -np.ones(len(s)), s, 1)

    def decision_function(self, X):
        K = kernel(X, self.support_vectors_, *self.kp_)
        return K @ self.dual_coef_[0] + self.intercept_[0]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0) * 1]
