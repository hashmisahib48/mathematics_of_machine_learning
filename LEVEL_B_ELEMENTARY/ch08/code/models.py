"""Three of the four event models of §8.2 (Algorithm 8.1, Step 5)."""
import numpy as np
from nb import _BaseDiscreteNB
rows = lambda a: a / a.sum(axis=1, keepdims=True)

class MultinomialNB(_BaseDiscreteNB):
    def _update_feature_log_prob(self, a):
        self.feature_log_prob_ = np.log(rows(self.feature_count_ + a))
    def _jll(self, X):
        return X @ self.feature_log_prob_.T + self.class_log_prior_

class BernoulliNB(_BaseDiscreteNB):
    def __init__(self, alpha=1.0, binarize=0.0, **kw):
        super().__init__(alpha, **kw); self.binarize = binarize
    def _prep(self, X):
        return X if self.binarize is None else 1.0 * (X > self.binarize)
    def _update_feature_log_prob(self, a):
        d = self.class_count_[:, None] + 2 * a
        self.feature_log_prob_ = np.log((self.feature_count_ + a) / d)
    def _jll(self, X):
        lp = self.feature_log_prob_
        neg = np.log(1 - np.exp(lp))           # ln(1 - theta)
        b = neg.sum(axis=1) + self.class_log_prior_
        return X @ (lp - neg).T + b

class ComplementNB(_BaseDiscreteNB):
    def __init__(self, alpha=1.0, norm=False, **kw):
        super().__init__(alpha, **kw); self.norm = norm
    def _update_feature_log_prob(self, a):
        N = self.feature_count_
        lg = np.log(rows(N.sum(axis=0) + a - N))   # complement counts
        self.feature_log_prob_ = (lg / lg.sum(axis=1, keepdims=True)
                                  if self.norm else -lg)
    def _jll(self, X):
        return X @ self.feature_log_prob_.T
