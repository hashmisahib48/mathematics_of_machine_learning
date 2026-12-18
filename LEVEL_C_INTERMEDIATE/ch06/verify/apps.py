"""Numbers of §6.7 (wine, macrodata, initialization, reg_covar)."""
import numpy as np, warnings, time
warnings.simplefilter('ignore')
import statsmodels.api as sm
from sklearn.mixture import GaussianMixture as G
import functools
Gt = functools.partial(G, tol=1e-6, max_iter=1000)   # wines and quarters in §6.7
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.datasets import load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
X, y = load_iris(return_X_y=True)
print('--- iris')
print('k-means ARI', round(ari(y, KMeans(3, n_init=10, random_state=0).fit_predict(X)), 3))
g = G(3, n_init=5, random_state=0).fit(X); lab = g.predict(X); P = g.predict_proba(X)
print('full K=3 lower bound', round(g.lower_bound_, 4), 'score', round(g.score(X), 4), 'loglik', round(g.score(X)*150, 2))
print('uncertain flowers (max r < 0.9):', int((P.max(1) < 0.9).sum()), ' max r<0.99:', int((P.max(1) < 0.99).sum()))
from sklearn.metrics import confusion_matrix; print(confusion_matrix(y, lab))
for K in [2, 3]:
    gg = Gt(K, n_init=5, random_state=0).fit(X); print('full K', K, 'bic', round(gg.bic(X), 1), 'aic', round(gg.aic(X), 1), 'loglik', round(gg.score(X)*150, 2), 'npar', gg._n_parameters())
for ct in ['full', 'tied', 'diag', 'spherical']:
    print(ct, 'npar K=3 p=4', G(3, covariance_type=ct).fit(X)._n_parameters())
print('aic by type and K')
for ct in ['full', 'tied', 'diag', 'spherical']:
    print(ct, [round(Gt(K, covariance_type=ct, n_init=5, random_state=0).fit(X).aic(X), 1) for K in range(1, 7)])
print('--- init_params on iris, n_init=1, seeds 0..19')
for ip in ['kmeans', 'k-means++', 'random', 'random_from_data']:
    lb = []; it = []; A = []
    for s in range(20):
        gg = G(3, init_params=ip, n_init=1, random_state=s, max_iter=1000).fit(X); lb.append(gg.lower_bound_); it.append(gg.n_iter_); A.append(ari(y, gg.predict(X)))
    lb = np.array(lb); print(f'{ip:17s} best {lb.max():.4f} worst {lb.min():.4f} hits best(within 1e-3) {(lb > lb.max()-1e-3).sum()} of -1.2015: {(lb > -1.2015-1e-3).sum()} median iters {np.median(it)} meanARI {np.mean(A):.3f}')
print('--- wine')
Xw, yw = load_wine(return_X_y=True); Z = StandardScaler().fit_transform(Xw); Pc = PCA(2).fit(Z); Z2 = Pc.transform(Z)
print('explained ratio 2 PCs', np.round(Pc.explained_variance_ratio_, 3), round(Pc.explained_variance_ratio_.sum(), 3))
for ct in ['full', 'tied', 'diag', 'spherical']:
    b = [Gt(K, covariance_type=ct, n_init=5, random_state=0).fit(Z2).bic(Z2) for K in range(1, 7)]
    gg = Gt(3, covariance_type=ct, n_init=5, random_state=0).fit(Z2)
    print(ct, np.round(b, 1), 'argmin K', np.argmin(b)+1, 'ARI K=3', round(ari(yw, gg.predict(Z2)), 3))
print('k-means 2 PCs ARI', round(ari(yw, KMeans(3, n_init=10, random_state=0).fit_predict(Z2)), 3))
for ct in ['full', 'tied', 'diag', 'spherical']:
    b = [Gt(K, covariance_type=ct, n_init=5, random_state=0).fit(Z).bic(Z) for K in range(1, 7)]
    gg = Gt(3, covariance_type=ct, n_init=5, random_state=0).fit(Z)
    print('13 feat', ct, np.round(b, 1), 'argmin', np.argmin(b)+1, 'ARI', round(ari(yw, gg.predict(Z)), 3), 'npar', gg._n_parameters())
print('k-means 13 ARI', round(ari(yw, KMeans(3, n_init=10, random_state=0).fit_predict(Z)), 3))
print('--- macrodata')
m = sm.datasets.macrodata.load_pandas().data
gdp = 400 * np.diff(np.log(m.realgdp.values)); inf = m.infl.values[1:]; yr = m.year.values[1:]
M = np.c_[gdp, inf]; print('n quarters', len(M), 'years', yr[0], m.quarter.values[1], '-', yr[-1], m.quarter.values[-1])
for K in range(1, 5):
    gg = Gt(K, n_init=10, random_state=0).fit(M); print(K, 'bic', round(gg.bic(M), 1), 'aic', round(gg.aic(M), 1))
g2 = Gt(2, n_init=10, random_state=0).fit(M); o = np.argsort(g2.means_[:, 1])
print('means (growth, infl)', np.round(g2.means_[o], 2), 'weights', np.round(g2.weights_[o], 3))
print('sd', [np.round(np.sqrt(np.diag(g2.covariances_[k])), 2) for k in o], 'corr', [round(g2.covariances_[k][0, 1]/np.sqrt(g2.covariances_[k][0, 0]*g2.covariances_[k][1, 1]), 2) for k in o])
r = g2.predict_proba(M)[:, o[1]]
for d in range(1950, 2010, 10):
    s = (yr >= d) & (yr < d+10); print(d, 's: n', s.sum(), 'mean r(high-infl)', round(r[s].mean(), 2), 'count r>0.5', int((r[s] > 0.5).sum()))
print('quarters r>0.5:', int((r > 0.5).sum()))
print('infl summary', round(inf.mean(), 2), round(inf.std(), 2), 'gdp', round(gdp.mean(), 2), round(gdp.std(), 2))
print('--- reg_covar demo: breast cancer full K=2')
from sklearn.datasets import load_breast_cancer
B = load_breast_cancer().data
for rc in [0.0, 1e-6, 1e-3]:
    try:
        gg = G(2, reg_covar=rc, random_state=0).fit(B); print(rc, 'ok', round(gg.score(B), 3))
    except Exception as e: print(rc, type(e).__name__, str(e)[:80])
print('--- digits, K = 10, reg_covar = 0 (WARNING box)')
from sklearn.datasets import load_digits
Dg = load_digits().data; print('pixels always 0:', int((Dg.max(0) == 0).sum()))
try: G(10, reg_covar=0, random_state=0).fit(Dg); print('fit ok')
except ValueError as e: print('ValueError:', str(e)[:60])
