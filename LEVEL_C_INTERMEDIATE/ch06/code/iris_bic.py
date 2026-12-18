"""BIC of GaussianMixture for the iris data, four covariance types."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
X, y = load_iris(return_X_y=True)
types = ['full', 'tied', 'diag', 'spherical']
opt = dict(n_init=5, random_state=0, tol=1e-6, max_iter=1000)
print('K        ' + ''.join(f'{K:>7d}' for K in range(1, 7)))
for ct in types:
    bic = [GaussianMixture(K, covariance_type=ct, **opt).fit(X)
           .bic(X) for K in range(1, 7)]
    print(f'{ct:9s}' + ''.join(f'{b:7.1f}' for b in bic))
for ct in types:
    g = GaussianMixture(3, covariance_type=ct, **opt).fit(X)
    lab = g.predict(X)
    print(f'{ct:9s} K=3  ARI {adjusted_rand_score(y, lab):.3f}'
          f'  sizes {np.bincount(lab)}  n_iter {g.n_iter_}')
