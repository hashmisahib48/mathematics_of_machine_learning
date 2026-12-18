"""Linear SVC: the dual problem, Eq. 8.2-9, solved by SciPy."""
import numpy as np
from scipy.optimize import minimize


class SVC:
    def __init__(self, C=1.0, tol=1e-6):
        self.C, self.tol = C, tol

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        Z = s[:, None] * X
        Q, n, C = Z @ Z.T, len(s), self.C   # Q_ij = y_i y_j x_i.x_j
        eq = {"type": "eq", "fun": lambda a: a @ s, "jac": lambda a: s}
        res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(n),
                       jac=lambda a: Q @ a - 1, method="SLSQP",
                       bounds=[(0, C)] * n, constraints=eq,
                       options={"ftol": 1e-12, "maxiter": 2000})
        a = np.where(res.x < self.tol * C, 0.0, res.x)
        w = Z.T @ a                                   # Eq. 8.2-12
        free = (a > 0) & (a < C * (1 - self.tol))
        b = np.mean(s[free] - X[free] @ w)            # Eq. 8.2-12
        sv = np.flatnonzero(a)
        self.support_ = sv[np.argsort(s[sv], kind="stable")]
        self.dual_coef_ = (a * s)[self.support_][None, :]
        self.n_support_ = np.bincount(s[sv] > 0, minlength=2)
        self.coef_, self.intercept_ = w[None, :], np.array([b])
        return self

    def decision_function(self, X):
        return X @ self.coef_[0] + self.intercept_[0]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0) * 1]
