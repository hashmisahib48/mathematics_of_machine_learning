"""DBSCAN (Algorithm 7.1) with the names of scikit-learn."""
import numpy as np
from scipy.spatial.distance import cdist

class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps, self.min_samples = eps, min_samples

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        D = cdist(X, X)                       # Euclidean distances
        nbrs = [np.flatnonzero(row <= self.eps) for row in D]
        core = np.array([len(N) >= self.min_samples for N in nbrs])
        labels = np.full(len(X), -1)          # all noise at first
        k = 0
        for i in np.flatnonzero(core):
            if labels[i] != -1:
                continue                      # already in a cluster
            stack = [i]
            while stack:                      # depth-first search
                j = stack.pop()
                if labels[j] != -1:
                    continue
                labels[j] = k
                if core[j]:                   # only cores expand
                    stack.extend(nbrs[j][labels[nbrs[j]] == -1])
            k += 1
        self.core_sample_indices_ = np.flatnonzero(core)
        self.components_ = X[core]
        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
