"""Numbers of Section 7.7."""
import warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn import cluster, metrics
from sklearn.datasets import load_iris, load_wine, load_digits
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
ari = metrics.adjusted_rand_score
def kdist(X, m): return np.sort(NearestNeighbors(n_neighbors=m).fit(X).kneighbors(X)[0][:, -1])
print('== iris, standardized, min_samples = 8')
ir = load_iris(); Z = StandardScaler().fit_transform(ir.data); y = ir.target
kd = kdist(Z, 8); print('8-dist percentiles 50/80/90/95:', np.percentile(kd, [50, 80, 90, 95]).round(3))
for e in [0.5, 0.6, 0.8, 1.0]:
    b = cluster.DBSCAN(eps=e, min_samples=8).fit(Z); l = b.labels_
    print(' eps', e, 'clusters', l.max() + 1, 'sizes', np.bincount(l[l >= 0]), 'noise', (l < 0).sum(), 'core', len(b.core_sample_indices_), 'ARI', round(ari(y, l), 3))
    if e == 0.8: print('  crosstab\n', pd.crosstab(y, l))
print(' KMeans(3) ARI', round(ari(y, cluster.KMeans(3, n_init=10, random_state=0).fit(Z).labels_), 3))
print('== wine, standardized')
w = load_wine(); Zw = StandardScaler().fit_transform(w.data); yw = w.target
S = -metrics.pairwise.euclidean_distances(Zw, squared=True); print(' median s', np.median(S).round(2), 'min s', S.min().round(2))
for p in [None, -50, -100, -200, -300, -500]:
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always'); a = cluster.AffinityPropagation(preference=p, random_state=0).fit(Zw)
    print(' pref', p, 'k', len(a.cluster_centers_indices_), 'iter', a.n_iter_, 'ARI', round(ari(yw, a.labels_), 3), 'warn', len(W))
a = cluster.AffinityPropagation(preference=-200, random_state=0).fit(Zw)
print(' exemplars (1-based)', a.cluster_centers_indices_ + 1, 'their classes', yw[a.cluster_centers_indices_], '\n', pd.crosstab(yw, a.labels_))
print(' KMeans(3) ARI', round(ari(yw, cluster.KMeans(3, n_init=10, random_state=0).fit(Zw).labels_), 3))
for m in [8, 26]:
    print(' DBSCAN m', m, '90% 1-NN..m-dist', np.percentile(kdist(Zw, m), [10, 50, 90]).round(2))
    for e in [2.0, 2.5, 3.0]:
        l = cluster.DBSCAN(eps=e, min_samples=m).fit(Zw).labels_; print('  eps', e, 'k', l.max() + 1, 'noise', (l < 0).sum(), 'ARI', round(ari(yw, l), 3))
print('== digits')
Xd, yd = load_digits(return_X_y=True)
Sd = -metrics.pairwise.euclidean_distances(Xd, squared=True); print(' median', np.median(Sd), 'min', Sd.min())
for p, dm in [(None, 0.5), (-20000, 0.9), (-50000, 0.5), (-50000, 0.9)]:
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always'); a = cluster.AffinityPropagation(preference=p, damping=dm, random_state=0).fit(Xd)
    print(' pref', p, 'damp', dm, 'k', len(a.cluster_centers_indices_), 'iter', a.n_iter_, 'ARI', round(ari(yd, a.labels_), 3), 'warn', len(W))
a = cluster.AffinityPropagation(preference=-50000, damping=0.9, random_state=0).fit(Xd)
print(' exemplar digits', yd[a.cluster_centers_indices_], 'sizes', np.bincount(a.labels_))
print(pd.crosstab(yd, a.labels_))
print(' KMeans(10) ARI', round(ari(yd, cluster.KMeans(10, n_init=10, random_state=0).fit(Xd).labels_), 3))
print('== macrodata')
d = sm.datasets.macrodata.load_pandas().data
g = 400 * np.log(d.realgdp).diff()
D = pd.DataFrame({'growth': g, 'infl': d.infl, 'unemp': d.unemp, 'tbill': d.tbilrate}).iloc[1:]
q = (d.year.astype(int).astype(str) + 'Q' + d.quarter.astype(int).astype(str)).iloc[1:].values
Zm = StandardScaler().fit_transform(D)
print(' 8-dist percentiles 50/90/95', np.percentile(kdist(Zm, 8), [50, 90, 95]).round(2))
for e in [1.5, 1.8, 2.0]:
    b = cluster.DBSCAN(eps=e, min_samples=8).fit(Zm); l = b.labels_
    print(' eps', e, 'clusters', l.max() + 1, 'noise', (l < 0).sum(), list(q[l < 0]))
l = cluster.DBSCAN(eps=1.8, min_samples=8).fit(Zm).labels_
print(D[l < 0].round(2).assign(q=q[l < 0]).to_string()); print(' means all\n', D.mean().round(2))
print('== ratio of nearest to 8th-nearest distance (point itself first), median')
for nm, Xs in [('iris', Z), ('wine', Zw)]:
    Dk = NearestNeighbors(n_neighbors=8).fit(Xs).kneighbors(Xs)[0]; print(' ', nm, np.median(Dk[:, 1] / Dk[:, 7]).round(3))
