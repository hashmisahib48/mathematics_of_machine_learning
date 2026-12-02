"""Nearest (shrunken) centroid classifier, Algorithm 10.1."""
import numpy as np

class NearestCentroid:
    def __init__(self, metric="euclidean", shrink_threshold=None):
        self.metric = metric
        self.shrink_threshold = shrink_threshold

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        self.classes_, yk = np.unique(y, return_inverse=True)
        n, K = len(y), len(self.classes_)
        nk = np.bincount(yk)
        mid = np.median if self.metric == "manhattan" else np.mean
        C = np.array([mid(X[yk == k], axis=0) for k in range(K)])
        s = np.sqrt(((X - C[yk]) ** 2).sum(axis=0) / (n - K))
        self.within_class_std_dev_ = s
        m = np.sqrt(1.0 / nk - 1.0 / n)[:, None]
        xbar = X.mean(axis=0)
        ms = m * (s + np.median(s))
        d = (C - xbar) / ms
        if self.shrink_threshold:
            d = np.sign(d) * np.maximum(np.abs(d)
                                        - self.shrink_threshold, 0)
            C = xbar + ms * d
        self.deviations_, self.centroids_ = d, C
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        diff = X[:, None, :] - self.centroids_[None, :, :]
        if self.metric == "manhattan":
            dist = np.abs(diff).sum(axis=2)
        else:
            dist = np.sqrt((diff ** 2).sum(axis=2))
        return self.classes_[dist.argmin(axis=1)]
