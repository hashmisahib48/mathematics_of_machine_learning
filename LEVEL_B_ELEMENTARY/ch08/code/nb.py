"""Discrete naive Bayes: the common part (Algorithms 8.1, 8.2)."""
import numpy as np

def logsumexp(a):                          # Eq. 2.4-4, row by row
    m = a.max(axis=1, keepdims=True)
    return m + np.log(np.exp(a - m).sum(axis=1, keepdims=True))

class _BaseDiscreteNB:
    def __init__(self, alpha=1.0, fit_prior=True, class_prior=None):
        self.alpha, self.fit_prior = alpha, fit_prior
        self.class_prior = class_prior
    def fit(self, X, y):
        X = self._prep(np.asarray(X, dtype=float))
        self.classes_, yi = np.unique(y, return_inverse=True)
        Y = np.eye(len(self.classes_))[yi]            # one-hot rows
        self.class_count_ = n = Y.sum(axis=0)           # n_c
        self.feature_count_ = Y.T @ X                   # N_cj
        if self.class_prior is not None:
            self.class_log_prior_ = np.log(self.class_prior)
        elif self.fit_prior:
            self.class_log_prior_ = np.log(n / n.sum())
        else:
            self.class_log_prior_ = np.full(len(n), -np.log(len(n)))
        self._update_feature_log_prob(self.alpha)
        return self

    def _prep(self, X):                  # BernoulliNB binarizes here
        return X
    def _scores(self, X):
        return self._jll(self._prep(np.asarray(X, dtype=float)))
    def predict(self, X):
        return self.classes_[np.argmax(self._scores(X), axis=1)]
    def predict_log_proba(self, X):
        jll = self._scores(X)
        return jll - logsumexp(jll)
    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))
