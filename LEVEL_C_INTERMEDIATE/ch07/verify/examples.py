"""Numbers of Examples 7.4-1 to 7.4-3 and of Sections 7.1-7.2."""
import sys, warnings
import numpy as np
sys.path.insert(0, '../code')
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn import cluster, metrics
from sklearn.datasets import load_iris
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from messages import update, exemplars
from affprop import AffinityPropagation
X = np.array([[0,0],[1,0],[0,1],[1,1],[2,0],[3,0],[4,0],[5,0],[6,0],[5,1],[6,1],[3,2]], float)
D = cdist(X, X); print('Example 7.4-1, eps=1.5, min_samples=4')
for i in range(12): print(i + 1, 'N =', list(np.flatnonzero(D[i] <= 1.5) + 1), 'n =', (D[i] <= 1.5).sum())
b = cluster.DBSCAN(eps=1.5, min_samples=4).fit(X); print('labels', b.labels_, 'core', b.core_sample_indices_ + 1)
o = np.r_[6:12, 0:6]; b2 = cluster.DBSCAN(eps=1.5, min_samples=4).fit(X[o])
print('order', o + 1, 'labels', b2.labels_)
print('distances 6 to 5 and 7:', D[5, 4], D[5, 6], ' 12 to nearest:', np.sort(D[11])[1].round(3))
print('Example 7.4-2: 4-distances (point itself first)')
kd = NearestNeighbors(n_neighbors=4).fit(X).kneighbors(X)[0][:, -1]
print(' d4 =', kd.round(3)); print(' sorted', np.sort(kd).round(3))
for e in [0.9, 1.2, 1.5, 2.0, 2.3]:
    l = cluster.DBSCAN(eps=e, min_samples=4).fit(X).labels_; print(' eps', e, 'labels', l)
print('Example 7.4-3')
x = np.array([0, 1, 3, 8, 9, 10.]); S = -(x[:, None] - x[None]) ** 2; p = np.median(S)
print('S\n', S, '\nmedian', p, ' off-diagonal median', np.median(S[~np.eye(6, dtype=bool)]))
S2 = S.copy(); np.fill_diagonal(S2, p)
R, A = update(S2, np.zeros((6, 6)), np.zeros((6, 6)), 0.5)
np.set_printoptions(linewidth=150)
print('R after 1\n', R, '\nA after 1\n', A, '\nr+a diag', np.diag(R) + np.diag(A))
Rn, An = R, A
for t in range(2, 6):
    Rn, An = update(S2, Rn, An, 0.5); print(' iter', t, 'evidence', (np.diag(Rn) + np.diag(An)).round(3))
a = AffinityPropagation(random_state=0).fit(x[:, None]); s = cluster.AffinityPropagation(random_state=0).fit(x[:, None])
print('own', a.cluster_centers_indices_ + 1, a.labels_, a.n_iter_, ' sklearn', s.cluster_centers_indices_ + 1, s.labels_, s.n_iter_)
for pr in [-2, -5, -17, -40, -100, -200]:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); s = cluster.AffinityPropagation(preference=pr, random_state=0).fit(x[:, None])
    print(' preference', pr, 'exemplars', s.cluster_centers_indices_ + 1, 'iter', s.n_iter_)
print('12 points AP default:', cluster.AffinityPropagation(random_state=0).fit(X).cluster_centers_indices_ + 1,
      'median', np.median(-cdist(X, X, 'sqeuclidean')))
Z = StandardScaler().fit_transform(load_iris().data)
for e in [0.3, 0.5, 0.8]:
    l1 = cluster.DBSCAN(eps=e, min_samples=1).fit(Z).labels_
    l2 = fcluster(linkage(Z, 'single'), e, 'distance')
    print('single-linkage check eps', e, metrics.adjusted_rand_score(l1, l2), l1.max() + 1)
