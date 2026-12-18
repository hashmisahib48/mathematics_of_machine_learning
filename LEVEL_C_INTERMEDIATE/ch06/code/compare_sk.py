"""Listing 6.1 and scikit-learn's GaussianMixture from one start."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.mixture import GaussianMixture as SkMixture
from gmm import GaussianMixture

def both(X, w, m, P):
    a = GaussianMixture(len(w), weights_init=w, means_init=m,
                        precisions_init=P).fit(X)
    b = SkMixture(len(w), weights_init=w, means_init=m,
                  precisions_init=P).fit(X)
    d = max(abs(getattr(a, k) - getattr(b, k)).max() for k in
            ['weights_', 'means_', 'covariances_'])
    print(f'n_iter {a.n_iter_} {b.n_iter_}  lower_bound_',
          f'{a.lower_bound_:.6f} {b.lower_bound_:.6f}  diff {d:.0e}')
    print('same labels:', (a.predict(X) == b.predict(X)).all())
    return b

x = np.array([[0], [1], [2], [5], [8], [9.]])        # Example 6.4-1
g = both(x, [0.5, 0.5], [[2], [8]], [[[0.25]], [[0.25]]])
print(g.weights_.round(3), g.means_.ravel().round(3),
      g.covariances_.ravel().round(3))
X, y = load_iris(return_X_y=True)                   # start of 'kmeans'
lab = KMeans(3, n_init=1, random_state=0).fit_predict(X)
w = np.bincount(lab) / len(X)
m = np.array([X[lab == k].mean(axis=0) for k in range(3)])
P = np.array([np.linalg.inv(np.cov(X[lab == k].T, bias=True)
              + 1e-6 * np.eye(4)) for k in range(3)])
g = both(X, w, m, P)
print('weights_', g.weights_.round(3))
