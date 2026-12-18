"""Data tables of Problems 7-1 to 7-3 and a check of every part (answers are not printed in the book)."""
import sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
sys.path.insert(0, '../code')
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn import cluster, metrics
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from dbscan import DBSCAN
from affprop import AffinityPropagation
from messages import update
ari = metrics.adjusted_rand_score
np.set_printoptions(linewidth=160)
def kdist(X, m): return NearestNeighbors(n_neighbors=m).fit(X).kneighbors(X)[0][:, -1]
print('===== 7-1 breast cancer, mean radius and mean concave points, standardized')
bc = load_breast_cancer(); df = pd.DataFrame(bc.data, columns=bc.feature_names)
F = StandardScaler().fit_transform(df[['mean radius', 'mean concave points']])
D = cdist(F, F); n = (D <= 0.3).sum(1)
b = cluster.DBSCAN(eps=0.3, min_samples=10).fit(F); l = b.labels_
sel = [172, 17, 22, 430, 257, 351]
T = pd.DataFrame({'tumor': sel, 'radius': F[sel, 0].round(2), 'concave': F[sel, 1].round(2), 'n': n[sel],
                  'diagnosis': np.where(bc.target[sel] == 0, 'malignant', 'benign')})
T.to_csv('../data/p7_1_tumors.csv', index=False); print(T.to_string())
Dr = cdist(T[['radius', 'concave']].values, T[['radius', 'concave']].values)
print(' distances from rounded table\n', Dr.round(3)); print(' exact\n', D[np.ix_(sel, sel)].round(3))
print(' labels', l[sel], 'core', np.isin(sel, b.core_sample_indices_))
print(' full: clusters', l.max() + 1, 'noise', (l < 0).sum(), 'crosstab (rows malignant, benign)\n', pd.crosstab(bc.target, l))
print(' 10-dist percentiles 50/80/90/95', np.percentile(kdist(F, 10), [50, 80, 90, 95]).round(3))
for e in [0.2, 0.3, 0.4, 0.5]:
    l2 = cluster.DBSCAN(eps=e, min_samples=10).fit(F).labels_
    print('  eps', e, 'k', l2.max() + 1, 'noise', (l2 < 0).sum(), 'malignant among noise', (bc.target[l2 < 0] == 0).sum())
Z30 = StandardScaler().fit_transform(bc.data)
print(' 30 features 60-dist percentiles', np.percentile(kdist(Z30, 60), [10, 50, 90]).round(2))
for e in [3, 4, 5, 6]:
    l3 = cluster.DBSCAN(eps=e, min_samples=60).fit(Z30).labels_
    print('  eps', e, 'k', l3.max() + 1, 'noise', (l3 < 0).sum(), 'ARI', round(ari(bc.target, l3), 3), 'malig noise', (bc.target[l3 < 0] == 0).sum())
print('  KMeans(2) ARI', round(ari(bc.target, cluster.KMeans(2, n_init=10, random_state=0).fit(Z30).labels_), 3))
print('  own class equal', np.array_equal(DBSCAN(0.3, min_samples=10).fit(F).labels_, l))
print('===== 7-2 statecrime')
sc = sm.datasets.statecrime.load_pandas().data
Zs = StandardScaler().fit_transform(sc[['murder', 'poverty']])
st = ['Vermont', 'New Hampshire', 'Mississippi', 'Louisiana', 'Ohio']
ix = [list(sc.index).index(s) for s in st]
T2 = pd.DataFrame({'state': st, 'murder': sc.murder.values[ix], 'poverty': sc.poverty.values[ix],
                   'z_murder': Zs[ix, 0].round(2), 'z_poverty': Zs[ix, 1].round(2)})
T2.to_csv('../data/p7_2_states.csv', index=False); print(T2.to_string())
Y = T2[['z_murder', 'z_poverty']].values
S = -cdist(Y, Y, 'sqeuclidean'); p = np.median(S); print(' S\n', S.round(4), '\n median', round(p, 4))
S2 = S.copy(); np.fill_diagonal(S2, p); R, A = update(S2, np.zeros((5, 5)), np.zeros((5, 5)), 0.5)
print(' R1\n', R.round(4), '\n A1\n', A.round(4))
a = cluster.AffinityPropagation(random_state=0).fit(Y); print(' AP 5 states exemplars', [st[i] for i in a.cluster_centers_indices_], a.labels_, a.n_iter_)
Z7 = StandardScaler().fit_transform(sc)
for X_, nm in [(Zs, '2 features'), (Z7, '7 features')]:
    Sx = -metrics.pairwise.euclidean_distances(X_, squared=True); print(' ', nm, 'median', np.median(Sx).round(3))
    for pr in [None, -5, -10, -20, -40, -80]:
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter('always'); a = cluster.AffinityPropagation(preference=pr, random_state=0).fit(X_)
        print('   pref', pr, 'k', len(a.cluster_centers_indices_), 'iter', a.n_iter_, 'warn', len(W), [sc.index[i] for i in a.cluster_centers_indices_] if len(a.cluster_centers_indices_) < 8 else '')
w4 = fcluster(linkage(Z7, 'ward'), 4, 'maxclust')
for pr in [-20, -40]:
    a = cluster.AffinityPropagation(preference=pr, random_state=0).fit(Z7); print('  ARI with Ward 4, pref', pr, round(ari(w4, a.labels_), 3), len(a.cluster_centers_indices_))
print('  own AP equal', np.array_equal(AffinityPropagation(preference=-20, random_state=0).fit(Z7).labels_, cluster.AffinityPropagation(preference=-20, random_state=0).fit(Z7).labels_))
print('===== 7-3 engel')
e = sm.datasets.engel.load_pandas().data
L = np.log10(e[['income', 'foodexp']].values); Ze = StandardScaler().fit_transform(L)
k5 = kdist(Ze, 5); o = np.argsort(-k5)[:6]
T3 = pd.DataFrame({'household': o + 1, 'income': e.income.values[o].round(1), 'foodexp': e.foodexp.values[o].round(1), 'd5': k5[o].round(3)})
T3.to_csv('../data/p7_3_households.csv', index=False); print(T3.to_string())
print(' 5-dist percentiles 50/90/95', np.percentile(k5, [50, 90, 95]).round(3), 'mean', L.mean(0).round(4), 'sd', L.std(0).round(4))
for eps in [0.3, 0.4, 0.45, 0.5]:
    b = cluster.DBSCAN(eps=eps, min_samples=5).fit(Ze); l = b.labels_
    nc = np.setdiff1d(np.arange(235), b.core_sample_indices_)
    print('  eps', eps, 'k', l.max() + 1, 'noise', list(np.flatnonzero(l < 0) + 1), 'non-core', len(nc), 'non-core with d5>eps', (k5 > eps).sum())
# regression residuals in logs (Level A least squares)
c = np.polyfit(L[:, 0], L[:, 1], 1); res = L[:, 1] - np.polyval(c, L[:, 0]); print(' slope', c.round(4), 'largest |res| households', list(np.argsort(-abs(res))[:6] + 1))
for pr in [None, -10, -20]:
    a = cluster.AffinityPropagation(preference=pr, random_state=0).fit(Ze); print(' AP pref', pr, 'k', len(a.cluster_centers_indices_), 'iter', a.n_iter_)
print('===== 7-3 extra parts')
print(' (f) core points at eps 0.45 =', len(cluster.DBSCAN(eps=0.45, min_samples=5).fit(Ze).core_sample_indices_))
Zr = StandardScaler().fit_transform(e[['income', 'foodexp']].values); kr = kdist(Zr, 5)
print(' raw 5-dist percentiles 50/90/95', np.percentile(kr, [50, 90, 95]).round(3), 'top', list(np.argsort(-kr)[:6] + 1), np.sort(kr)[::-1][:6].round(3))
for eps in [0.3, 0.45, 0.6]:
    l = cluster.DBSCAN(eps=eps, min_samples=5).fit(Zr).labels_; print('  raw eps', eps, 'k', l.max() + 1, 'noise', list(np.flatnonzero(l < 0) + 1))
for pr in [-1, -5]:
    a = cluster.AffinityPropagation(preference=pr, random_state=0).fit(Ze); print(' AP pref', pr, 'k', len(a.cluster_centers_indices_), 'iter', a.n_iter_)
print(' 7-2 (c) own AP five states', AffinityPropagation(random_state=0).fit(Y).cluster_centers_indices_, AffinityPropagation(random_state=0).fit(Y).n_iter_)
