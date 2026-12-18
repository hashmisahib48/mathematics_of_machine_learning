"""Data tables of Problems 4-1 to 4-3 and a check of every part."""
import os, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import kneighbors_graph
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
D = os.path.join('..', 'data')
# ---- 4-1
df = sm.datasets.statecrime.load_pandas().data; df.index = df.index.str.strip()
Z = pd.DataFrame(StandardScaler().fit_transform(df), index=df.index, columns=df.columns)
S = ['Louisiana', 'Mississippi', 'Nevada', 'New Hampshire', 'Utah', 'Vermont']
T = Z.loc[S, ['murder', 'poverty', 'single']].round(2); T.to_csv(os.path.join(D, 'p4_1_states.csv')); print(T)
print(df.loc[S, ['murder', 'poverty', 'single']])
d = pdist(T.values); print(pd.DataFrame(squareform(d).round(3), index=S, columns=S))
for L in ['single', 'complete', 'average']:
    Zl = linkage(T.values, L); print(L, Zl[:, :2].astype(int).tolist(), Zl[:, 2].round(3), 'r_c %.3f' % cophenet(Zl, d)[0])
X = Z.values; lab = fcluster(linkage(X, 'ward'), 3, 'maxclust')
keep = df.index != 'District of Columbia'
Xd = StandardScaler().fit_transform(df[keep]); lab2 = fcluster(linkage(Xd, 'ward'), 3, 'maxclust')
lab50 = fcluster(linkage(X[keep], 'ward'), 3, 'maxclust')
print('ward K=3 sizes with DC', np.bincount(lab)[1:], 'without DC restandardized', np.bincount(lab2)[1:], 'ARI vs labels with DC (K=3, 50 states):', round(ari(lab[keep], lab2), 3))
X3 = Z[['murder', 'poverty', 'single']].values
print('3 features vs 7: ARI K=4', round(ari(fcluster(linkage(X3, 'ward'), 4, 'maxclust'), fcluster(linkage(X, 'ward'), 4, 'maxclust')), 3))
# ---- 4-2
Xw, yw = load_wine(return_X_y=True); A = StandardScaler().fit_transform(Xw)
Zw = linkage(A, 'ward'); lab = fcluster(Zw, 3, 'maxclust'); n = np.bincount(lab)[1:]
C = np.array([A[lab == k].mean(0) for k in (1, 2, 3)]); D2 = squareform(pdist(C))**2
tab = pd.DataFrame({'n': n, 'sq_to_1': D2[0].round(3), 'sq_to_2': D2[1].round(3), 'sq_to_3': D2[2].round(3)}, index=[1, 2, 3])
tab.to_csv(os.path.join(D, 'p4_2_wine_clusters.csv')); print(tab)
Dl = {(i, j): n[i] * n[j] / (n[i] + n[j]) * D2[i, j] for i, j in [(0, 1), (0, 2), (1, 2)]}; print('Delta', {k: round(v, 2) for k, v in Dl.items()})
fin = ((n[1] + n[0]) * Dl[(0, 1)] + (n[2] + n[0]) * Dl[(0, 2)] - n[0] * Dl[(1, 2)]) / n.sum()
print('final Delta by LW %.2f' % fin, 'h', np.sqrt(2 * fin).round(3), np.sqrt(2 * Dl[(1, 2)]).round(3), 'Z last', Zw[-2:, 2].round(3))
print('J1', len(A) * A.shape[1], 'J3', round(2314 - Dl[(1, 2)] - fin, 2))
km = KMeans(3, init=C, n_init=1).fit(A); print('kmeans from Ward centroids: inertia %.2f iters %d ARI %.3f' % (km.inertia_, km.n_iter_, ari(yw, km.labels_)))
print(pd.crosstab(yw, lab))
for k in (3, 5, 10, 15):
    a = AgglomerativeClustering(3, connectivity=kneighbors_graph(A, k)).fit(A); print('conn', k, round(ari(yw, a.labels_), 3))
# ---- 4-3
bc = load_breast_cancer(); R = np.corrcoef(bc.data.T); Dc = 1 - np.abs(R); nm = bc.feature_names
idx = [0, 1, 2, 4, 8]; tab = pd.DataFrame(R[np.ix_(idx, idx)].round(3), index=nm[idx], columns=nm[idx])
tab.to_csv(os.path.join(D, 'p4_3_cancer_corr.csv')); print(tab)
Dt = 1 - np.abs(tab.values); Lt = linkage(squareform(Dt, checks=False), 'average'); print('5 features', Lt.round(4))
print('final by hand', np.mean([Dt[i, j] for i in (0, 1, 2) for j in (3, 4)]).round(4))
Lf = linkage(squareform(Dc, checks=False), 'average')
for t in (0.1, 0.2, 0.3, 0.5):
    a = AgglomerativeClustering(None, metric='precomputed', linkage='average', distance_threshold=t).fit(Dc)
    print('t', t, 'fcluster', fcluster(Lf, t, 'distance').max(), 'sklearn', a.n_clusters_)
g = fcluster(Lf, 0.2, 'distance'); rep = [np.flatnonzero(g == k)[0] for k in np.unique(g)]
cv = StratifiedKFold(5, shuffle=True, random_state=0); m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
print('reps', len(rep), 'CV all %.3f reps %.3f' % (cross_val_score(m, bc.data, bc.target, cv=cv).mean(), cross_val_score(m, bc.data[:, rep], bc.target, cv=cv).mean()))
try: AgglomerativeClustering(None, metric='precomputed', linkage='ward', distance_threshold=0.2).fit(Dc)
except ValueError as e: print('ward precomputed:', str(e)[:70])
# 4-3 (d): other linkages at t = 0.2
for L in ['single', 'complete']:
    a = AgglomerativeClustering(None, metric='precomputed', linkage=L, distance_threshold=0.2).fit(Dc)
    print('t 0.2', L, a.n_clusters_, fcluster(linkage(squareform(Dc, checks=False), L), 0.2, 'distance').max())
# 4-3 (e): cophenetic correlation of the five-feature tree
ct = cophenet(Lt, squareform(Dt, checks=False)); print('5 features r_c %.4f' % ct[0], ct[1].round(4))
# 4-2 (f): Eq. 4.2-6 from distances_
a = AgglomerativeClustering(3, compute_distances=True).fit(A); h = a.distances_
print('sum h^2/2 %.2f  J3 %.2f' % ((h**2 / 2).sum(), (h[:-2]**2 / 2).sum()), 'J2 %.2f' % (h[:-1]**2 / 2).sum())
print('KMeans(2) inertia %.2f' % KMeans(2, n_init=10, random_state=0).fit(A).inertia_)
