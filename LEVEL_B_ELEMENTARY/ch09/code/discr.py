"""Gaussian class models, Algorithm 9.1: shared part and QDA."""
import numpy as np
from scipy.special import softmax

class Discriminant:
    def _estimate(self, X, y):
        self.classes_, yk = np.unique(y, return_inverse=True)
        nk = np.bincount(yk)
        self.priors_ = (nk / len(y) if self.priors is None
                        else np.asarray(self.priors, float))
        D = [X[yk == k] for k in range(len(nk))]
        self.means_ = np.array([d.mean(axis=0) for d in D])
        D = [d - m for d, m in zip(D, self.means_)]
        return [d.T @ d / len(d) for d in D]       # Sigma_k

    def predict_proba(self, X):
        return softmax(self.decision_function(X), axis=1)

    def predict(self, X):
        k = np.argmax(self.decision_function(X), axis=1)
        return self.classes_[k]

class QDA(Discriminant):
    def __init__(self, priors=None, reg_param=0.0):
        self.priors, self.reg_param = priors, reg_param

    def fit(self, X, y):
        r, p = self.reg_param, X.shape[1]
        Sk = self._estimate(X, y)
        self.covariance_ = [(1 - r) * S + r * np.eye(p) for S in Sk]
        return self

    def decision_function(self, X):
        d = []
        for pk, m, S in zip(self.priors_, self.means_,
                            self.covariance_):
            q = np.sum((X - m) * np.linalg.solve(S, (X - m).T).T, 1)
            d.append(np.log(pk) - 0.5 * np.linalg.slogdet(S)[1] - q / 2)
        return np.array(d).T
