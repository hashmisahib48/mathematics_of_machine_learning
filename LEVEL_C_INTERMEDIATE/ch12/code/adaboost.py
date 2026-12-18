"""Discrete AdaBoost (SAMME), Algorithm 12.1, sklearn's names."""
import numpy as np
from sklearn import base, tree

class AdaBoostClassifier:
    def __init__(self, estimator=None, n_estimators=50,
                 learning_rate=1.0, random_state=None):
        self.estimator, self.M = estimator, n_estimators
        self.nu, self.random_state = learning_rate, random_state

    def fit(self, X, y):
        h0 = self.estimator or tree.DecisionTreeClassifier(max_depth=1)
        self.classes_ = np.unique(y); K = len(self.classes_)
        rng = np.random.RandomState(self.random_state)
        w = np.full(len(y), 1 / len(y)); a_, e_, H = [], [], []
        for m in range(self.M):
            w = np.clip(w, np.finfo(float).eps, None)
            seed = rng.randint(np.iinfo(np.int32).max)
            h = base.clone(h0).set_params(random_state=seed)
            wrong = h.fit(X, y, sample_weight=w).predict(X) != y
            eps = np.average(wrong, weights=w)
            if eps >= 1 - 1 / K: break
            H.append(h); e_.append(eps); a_.append(1.0)
            if eps <= 0: break
            a_[-1] = self.nu * (np.log((1 - eps) / eps) + np.log(K - 1))
            w = w * np.exp(a_[-1] * wrong); w /= w.sum()
        self.estimators_, self.estimator_errors_ = H, np.array(e_)
        self.estimator_weights_ = np.array(a_)
        return self

    def predict(self, X):
        votes = np.zeros((len(X), len(self.classes_)))
        for a, h in zip(self.estimator_weights_, self.estimators_):
            votes += a * (h.predict(X)[:, None] == self.classes_)
        return self.classes_[votes.argmax(axis=1)]
