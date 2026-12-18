"""Kernel SVR: the same solver with 2n variables (Eq. 9.2-15)."""
import numpy as np
from ksvm import SVC


class SVR(SVC):
    def __init__(self, epsilon=0.1, **kw):
        super().__init__(**kw)
        self.epsilon = epsilon

    def fit(self, X, y):
        e, n = self.epsilon, len(y)
        p, s = np.r_[e - y, e + y], np.r_[np.ones(n), -np.ones(n)]
        return self._fit(X, p, s, 2)

    predict = SVC.decision_function
