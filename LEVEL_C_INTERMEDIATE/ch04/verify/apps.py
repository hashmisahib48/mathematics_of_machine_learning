"""Every number of Sections 4.6 and 4.7 (besides Listing 4.3)."""
import sys, warnings, numpy as np, statsmodels.api as sm
sys.path.insert(0, '../code')
from agglo import AgglomerativeClustering as Own
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris, load_wine
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
df = sm.datasets.statecrime.load_pandas().data; df.index = df.index.str.strip()
X = StandardScaler().fit_transform(df)
for L in ['single', 'average']:
    lab = fcluster(linkage(X, L), 4, 'maxclust'); c = np.bincount(lab)
    print('states', L, 'singletons', [df.index[lab == k][0] for k in range(1, 5) if c[k] == 1])
Z = linkage(X, 'ward'); print('ward last heights', Z[-5:, 2].round(3))
sk = AgglomerativeClustering(None, distance_threshold=0).fit(X)
print('sklearn distances_ = scipy ward heights:', np.allclose(sk.distances_, Z[:, 2]), 'n_clusters_ at t=0', sk.n_clusters_)
own = Own(4, 'ward').fit(X); print('own ward on states agrees:', np.allclose(own.distances_, Z[:, 2]), ari(own.labels_, fcluster(Z, 4, 'maxclust')))
lab4 = fcluster(Z, 4, 'maxclust')
for k in range(1, 5): print('cluster', k, (lab4 == k).sum(), list(df.index[lab4 == k]))
dc = df.drop('District of Columbia'); Xd = StandardScaler().fit_transform(dc)
print('without DC: ward 3 clusters sizes', np.bincount(fcluster(linkage(Xd, 'ward'), 3, 'maxclust'))[1:])
# iris
Xi, yi = load_iris(return_X_y=True); di = pdist(Xi)
for L in ['single', 'complete', 'average', 'ward']:
    Zi = linkage(Xi, L); lab = fcluster(Zi, 3, 'maxclust')
    print('iris', L, 'r_c %.3f ARI %.3f' % (cophenet(Zi, di)[0], ari(yi, lab)), sorted(np.bincount(lab)[1:].tolist(), reverse=True))
print('iris kmeans raw ARI %.3f' % ari(yi, KMeans(3, n_init=10, random_state=0).fit_predict(Xi)))
lab = fcluster(linkage(Xi, 'average'), 3, 'maxclust'); import pandas as pd; print(pd.crosstab(yi, lab))
# wine
Xw, yw = load_wine(return_X_y=True); A = StandardScaler().fit_transform(Xw); dw = pdist(A)
for L in ['single', 'complete', 'average', 'ward']:
    Zw = linkage(A, L); lab = fcluster(Zw, 3, 'maxclust')
    print('wine', L, 'r_c %.3f ARI %.3f' % (cophenet(Zw, dw)[0], ari(yw, lab)), sorted(np.bincount(lab)[1:].tolist(), reverse=True))
km = KMeans(3, n_init=10, random_state=0).fit(A); print('wine kmeans ARI %.3f inertia %.2f' % (ari(yw, km.labels_), km.inertia_))
Zw = linkage(A, 'ward'); h = Zw[:, 2]
print('wine total SS', (A**2).sum().round(2), 'sum h^2/2', (h**2 / 2).sum().round(2), 'J3', (h[:-2]**2 / 2).sum().round(2), 'last heights', h[-4:].round(3))
for t in (20,): print('wine threshold', t, AgglomerativeClustering(None, distance_threshold=t).fit(A).n_clusters_)
for k in (3, 5, 10, 15):
    G = kneighbors_graph(A, k, include_self=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); a = AgglomerativeClustering(3, connectivity=G).fit(A)
    print('wine connectivity k=%d ARI %.3f components %d warnings %d' % (k, ari(yw, a.labels_), a.n_connected_components_, len(w)), np.bincount(a.labels_))
