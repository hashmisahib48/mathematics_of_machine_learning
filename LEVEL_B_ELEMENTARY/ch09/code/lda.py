"""Linear discriminant analysis, Algorithm 9.1 (LDA branch)."""
import numpy as np
from scipy.linalg import eigh
from discr import Discriminant

class LDA(Discriminant):
    def __init__(self, priors=None, shrinkage=None):
        self.priors, self.shrinkage = priors, shrinkage

    def fit(self, X, y):
        p, a = X.shape[1], self.shrinkage or 0.0
        Sk = self._estimate(X, y)
        Sk = [(1 - a) * S + a * np.trace(S) / p * np.eye(p)
              for S in Sk]
        S = sum(pk * Sj for pk, Sj in zip(self.priors_, Sk))
        self.covariance_ = S
        self.coef_ = np.linalg.solve(S, self.means_.T).T
        self.intercept_ = (np.log(self.priors_) - 0.5 *
                           np.sum(self.coef_ * self.means_, axis=1))
        self.xbar_ = self.priors_ @ self.means_
        M = self.means_ - self.xbar_
        lam, V = eigh((M.T * self.priors_) @ M, S)
        r = min(len(self.classes_) - 1, p)
        self.scalings_ = V[:, ::-1][:, :r]
        self.explained_variance_ratio_ = lam[::-1][:r] / lam.sum()
        return self

    def decision_function(self, X):
        return X @ self.coef_.T + self.intercept_

    def transform(self, X):
        return (X - self.xbar_) @ self.scalings_
