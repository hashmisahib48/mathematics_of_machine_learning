"""Bisecting k-means (Algorithm 5.3), a subset of scikit-learn's."""
import numpy as np
from twomeans import two_means

class BisectingKMeans:
    def __init__(self, n_clusters=8, random_state=None,
                 bisecting_strategy="biggest_inertia"):
        self.n_clusters, self.random_state = n_clusters, random_state
        self.bisecting_strategy = bisecting_strategy

    def fit(self, X):
        rng = np.random.RandomState(self.random_state)
        big = self.bisecting_strategy == "biggest_inertia"
        tree = [(np.arange(len(X)), None, 0.0)]  # idx, center, score
        for _ in range(self.n_clusters - 1):
            j = np.argmax([s for *_, s in tree]); idx = tree[j][0]
            m = len(idx)
            C0 = X[rng.choice(idx, 2, False, np.ones(m) / m)]
            lab, C, sse = two_means(X[idx], C0)
            s = sse if big else np.bincount(lab, minlength=2)
            tree[j:j+1] = [(idx[lab == k], C[k], s[k]) for k in (0, 1)]
        self.labels_ = np.zeros(len(X), int)
        for k, (idx, *_) in enumerate(tree): self.labels_[idx] = k
        self.cluster_centers_ = C = np.array([c for _, c, _ in tree])
        self.inertia_ = ((X - C[self.labels_]) ** 2).sum()
        return self
