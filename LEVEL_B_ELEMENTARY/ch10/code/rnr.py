"""Radius neighbors regressor, Algorithm 10.2 for numerical targets."""
import numpy as np

class RadiusNeighborsRegressor:
    def __init__(self, radius=1.0, weights="uniform"):
        self.radius, self.weights = radius, weights

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)
        return self

    def _votes(self, z):
        d = np.sqrt(((self.X_ - z) ** 2).sum(axis=1))
        inside = np.flatnonzero(d <= self.radius)
        d = d[inside]
        if self.weights == "uniform":
            return inside, np.ones(len(d))
        if (d == 0).any():
            return inside, (d == 0) * 1.0
        return inside, 1.0 / d

    def predict(self, X):
        out = np.full(len(X), np.nan)
        for i, z in enumerate(np.asarray(X, float)):
            inside, v = self._votes(z)
            if len(inside):
                out[i] = v @ self.y_[inside] / v.sum()
        return out
