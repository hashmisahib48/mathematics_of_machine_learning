"""Mini-batch k-means (Algorithm 5.2), a subset of scikit-learn's."""
import numpy as np
from kmtools import kmeans_plusplus, sqdist
from mbstep import minibatch_step

class MiniBatchKMeans:
    def __init__(self, n_clusters=8, init="k-means++", max_iter=100,
                 batch_size=1024, random_state=None,
                 max_no_improvement=10, reassignment_ratio=0.01):
        self.n_clusters, self.init = n_clusters, init
        self.max_iter, self.batch_size = max_iter, batch_size
        self.random_state, self.ratio = random_state, reassignment_ratio
        self.max_no_improvement = max_no_improvement

    def fit(self, X):
        rng = np.random.RandomState(self.random_state)
        n, K = X.shape[0], self.n_clusters
        b = min(self.batch_size, n); a = min(2 * b / (n + 1), 1)
        m = min(3 * b if 3 * b >= K else 3 * K, n)
        rng.randint(0, n, m)
        S = X[rng.randint(0, n, m)] if m < n else X
        C = (kmeans_plusplus(S, K, rng)[0] if isinstance(self.init, str)
             else np.array(self.init, float))
        N = np.zeros(K); ewa = best = None; bad = seen = 0
        for t in range((self.max_iter * n) // b):
            B = X[rng.choice(n, b, p=np.full(n, 1 / n))]
            seen = 0 if seen + b >= 10 * K or min(N) == 0 else seen + b
            J = minibatch_step(B, C, N, rng, seen == 0, self.ratio) / b
            if t == 0: continue
            ewa = J if ewa is None else ewa * (1 - a) + J * a
            if best is None or ewa < best: best, bad = ewa, 0
            else: bad += 1
            if bad >= self.max_no_improvement: break
        d = sqdist(X, C); self.cluster_centers_, self.n_steps_ = C, t+1
        self.labels_, self.inertia_ = d.argmin(1), d.min(1).sum()
        return self
