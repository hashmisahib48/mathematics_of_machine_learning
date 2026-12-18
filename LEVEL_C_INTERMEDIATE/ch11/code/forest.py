"""Random forests, extra trees and permutation importance."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from bagging import BaggingClassifier, MAX_INT


class RandomForestClassifier(BaggingClassifier):
    splitter = "best"

    def __init__(self, n_estimators=100, max_features="sqrt",
                 random_state=None):
        super().__init__(n_estimators, random_state)
        self.max_features = max_features

    def _tree(self, seed):                     # the seed itself
        return DecisionTreeClassifier(splitter=self.splitter,
                                      max_features=self.max_features,
                                      random_state=seed)


class ExtraTreesClassifier(RandomForestClassifier):
    splitter = "random"                        # random thresholds


def permutation_importance(model, X, y, n_repeats=5, seed=0):
    acc = lambda Z: np.mean(model.predict(Z) == y)
    s = np.random.RandomState(seed).randint(MAX_INT + 1)
    imp = np.zeros((X.shape[1], n_repeats))
    for j in range(X.shape[1]):
        rs, idx = np.random.RandomState(s), np.arange(len(y))
        Xp = X.copy()
        for k in range(n_repeats):
            rs.shuffle(idx)
            Xp[:, j] = Xp[idx, j]              # permute column j
            imp[j, k] = acc(X) - acc(Xp)
    return imp
