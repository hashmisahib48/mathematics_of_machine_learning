"""Radius neighbors classifier, Algorithm 10.2 for classes."""
import numpy as np
from rnr import RadiusNeighborsRegressor

class RadiusNeighborsClassifier(RadiusNeighborsRegressor):
    def __init__(self, radius=1.0, weights="uniform",
                 outlier_label=None):
        super().__init__(radius, weights)
        self.outlier_label = outlier_label

    def fit(self, X, y):
        self.classes_, yk = np.unique(y, return_inverse=True)
        return super().fit(X, yk)

    def predict_proba(self, X):
        K = len(self.classes_); P = np.zeros((len(X), K))
        for i, z in enumerate(np.asarray(X, float)):
            inside, v = self._votes(z)
            if len(inside):
                P[i] = np.bincount(self.y_[inside], v, K) / v.sum()
            elif self.outlier_label is None:
                raise ValueError(f"no neighbors for sample {i}")
            else:
                P[i] = self.classes_ == self.outlier_label
        return P

    def predict(self, X):
        P = self.predict_proba(X)
        lab = self.classes_[P.argmax(axis=1)]
        return np.where(P.sum(axis=1) > 0, lab, self.outlier_label)
