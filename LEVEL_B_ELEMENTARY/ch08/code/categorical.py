"""CategoricalNB as a multinomial model on indicator columns."""
import numpy as np
from nb import _BaseDiscreteNB
from models import rows

class CategoricalNB(_BaseDiscreteNB):
    def __init__(self, alpha=1.0, min_categories=None, **kw):
        super().__init__(alpha, **kw)
        self.min_categories = min_categories
    def fit(self, X, y):
        K = np.asarray(X, dtype=int).max(axis=0) + 1
        if self.min_categories is not None:
            K = np.maximum(K, self.min_categories)
        self.n_categories_ = K                     # K_j
        return super().fit(X, y)
    def _prep(self, X):                # one indicator per category
        X = X.astype(int)
        return np.hstack([np.eye(k)[X[:, j]]
                          for j, k in enumerate(self.n_categories_)])
    def _update_feature_log_prob(self, a):
        cut = np.cumsum(self.n_categories_)[:-1]
        N = np.split(self.feature_count_, cut, axis=1)
        self.category_count_ = N                   # N_cjk, per feature
        self.feature_log_prob_ = [np.log(rows(c + a)) for c in N]
    def _jll(self, X):
        W = np.hstack(self.feature_log_prob_)
        return X @ W.T + self.class_log_prior_
