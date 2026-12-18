"""Bagged trees, Algorithm 11.1 with m = p, on scikit-learn's trees."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
MAX_INT = np.iinfo(np.int32).max

class BaggingClassifier:
    def __init__(self, n_estimators=10, random_state=None):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _tree(self, seed):                     # the tree's own seed
        s = np.random.RandomState(seed).randint(MAX_INT)
        return DecisionTreeClassifier(random_state=s)

    def fit(self, X, y):
        self.classes_, yk = np.unique(y, return_inverse=True)
        n, rs = len(y), np.random.RandomState(self.random_state)
        self.estimators_, P = [], np.zeros((n, len(self.classes_)))
        for _ in range(self.n_estimators):
            seed = rs.randint(MAX_INT)
            idx = np.random.RandomState(seed).randint(0, n, n)
            w = np.bincount(idx, minlength=n)        # copies of rows
            tree = self._tree(seed).fit(X, yk, sample_weight=w)
            P[w == 0] += tree.predict_proba(X[w == 0])   # out of bag
            self.estimators_.append(tree)
        self.oob_decision_function_ = P / P.sum(1, keepdims=True)
        self.oob_score_ = np.mean(P.argmax(1) == yk)
        return self

    def predict_proba(self, X):
        P = sum(t.predict_proba(X) for t in self.estimators_)
        return P / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
