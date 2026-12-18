"""Data, given values and a check of every part of Problems 6-1 to 6-3."""
import numpy as np, pandas as pd, warnings, os
warnings.simplefilter('ignore')
import statsmodels.api as sm
from scipy.stats import norm, multivariate_normal as mvn
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture as G0
import functools
G = functools.partial(G0, tol=1e-6, max_iter=1000)   # the setting stated in the problems
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
print('=== 6-1 Nile')
d = sm.datasets.nile.load_pandas().data; yr = d.year.values.astype(int); x = d.volume.values; X = x[:, None]
L = {}
for K in [1, 2, 3]:
    g = G(K, n_init=10, random_state=0).fit(X); L[K] = g.score(X) * 100
    print(K, 'loglik', round(L[K], 2), 'aic', round(g.aic(X), 2), 'bic', round(g.bic(X), 2), 'npar', g._n_parameters(), 'means', np.round(g.means_.ravel(), 1), 'sd', np.round(np.sqrt(g.covariances_.ravel()), 1), 'w', np.round(g.weights_, 3))
g2 = G(2, n_init=10, random_state=0).fit(X); o = np.argsort(g2.means_.ravel())
w, m, s = g2.weights_[o], g2.means_.ravel()[o], np.sqrt(g2.covariances_.ravel()[o])
print('given (rounded): w', np.round(w, 3), 'mean', np.round(m, 1), 'sd', np.round(s, 1))
sel = [1871, 1877, 1888, 1899, 1913, 1916, 1950, 1964]
tab = pd.DataFrame({'year': sel, 'volume': [int(x[yr == t][0]) for t in sel]})
tab.to_csv(os.path.join(D, 'p6_1_nile.csv'), index=False); print(tab.T)
wr, mr, sr = np.round(w, 3), np.round(m, 1), np.round(s, 1)
for v in tab.volume:
    J = wr * norm.pdf(v, mr, sr); print(' flow', v, 'r_high (rounded params) =', round(J[1]/J.sum(), 3), ' exact', round(g2.predict_proba([[v]])[0, o[1]], 3))
for K, dK in [(1, 2), (2, 5), (3, 8)]:
    print(f' K={K} d={dK} AIC={-2*L[K]+2*dK:.2f} BIC={-2*L[K]+dK*np.log(100):.2f}')
r = g2.predict_proba(X)[:, o[1]]; print(' years with r_high>0.5 before 1899:', int((r[yr < 1899] > 0.5).sum()), 'of', (yr < 1899).sum(), ' after:', int((r[yr >= 1899] > 0.5).sum()), 'of', (yr >= 1899).sum())
print(' period means', round(x[yr < 1899].mean(), 1), round(x[yr >= 1899].mean(), 1), 'sd', round(x[yr < 1899].std(), 1), round(x[yr >= 1899].std(), 1))
gi = G(2, means_init=[[850], [1100]], random_state=0).fit(X); print(' init at period means: means', np.round(np.sort(gi.means_.ravel()), 1), 'n_iter', gi.n_iter_)
for s_ in range(5):
    gg = G(2, init_params='random_from_data', random_state=s_).fit(X); print('  rfd seed', s_, round(gg.lower_bound_, 4), np.round(np.sort(gg.means_.ravel()), 1))
print('=== 6-2 breast cancer')
bc = load_breast_cancer(); fn = list(bc.feature_names)
A = np.c_[bc.data[:, fn.index('worst radius')], 100 * bc.data[:, fn.index('worst concave points')]]; yb = bc.target
gb = G(2, n_init=5, random_state=0).fit(A); ob = np.argsort(gb.means_[:, 0])
print('weights', np.round(gb.weights_[ob], 3)); print('means', np.round(gb.means_[ob], 2)); print('cov', np.round(gb.covariances_[ob], 2))
print('ARI', round(ari(yb, gb.predict(A)), 3), 'bic', round(gb.bic(A), 1))
pd.DataFrame({'component': [1, 2], 'weight': np.round(gb.weights_[ob], 3), 'mean_radius': np.round(gb.means_[ob, 0], 2), 'mean_cp': np.round(gb.means_[ob, 1], 2),
              'var_radius': np.round(gb.covariances_[ob, 0, 0], 2), 'cov': np.round(gb.covariances_[ob, 0, 1], 2), 'var_cp': np.round(gb.covariances_[ob, 1, 1], 2)}).to_csv(os.path.join(D, 'p6_2_cancer_gmm.csv'), index=False)
Wr = np.round(gb.weights_[ob], 3); Mr = np.round(gb.means_[ob], 2); Cr = np.round(gb.covariances_[ob], 2)
for t in [(17.0, 10.0), (20.0, 15.0)]:
    lj = [np.log(Wr[k]) + mvn.logpdf(t, Mr[k], Cr[k]) for k in range(2)]
    qf = [float((np.array(t)-Mr[k]) @ np.linalg.inv(Cr[k]) @ (np.array(t)-Mr[k])) for k in range(2)]
    print(' tumor', t, 'det', [round(np.linalg.det(Cr[k]), 2) for k in range(2)], 'quad', np.round(qf, 3), 'logjoint', np.round(lj, 3), 'r2', round(np.exp(lj[1]-logsumexp(lj)), 3))
for ct in ['full', 'tied', 'diag', 'spherical']:
    b = [G(K, covariance_type=ct, n_init=5, random_state=0).fit(A).bic(A) for K in range(1, 6)]
    gg = G(2, covariance_type=ct, n_init=5, random_state=0).fit(A); print(' ', ct, np.round(b, 1), 'argmin', np.argmin(b)+1, 'ARI K=2', round(ari(yb, gg.predict(A)), 3))
for p in [2, 30]:
    print(' npar K=2 p', p, {ct: G(2, covariance_type=ct).fit(bc.data[:, :p] if p == 30 else A)._n_parameters() for ct in ['full', 'tied', 'diag', 'spherical']})
for rc in [0.0, 1e-6, 1e-3, 1e-1]:
    try: gg = G(2, reg_covar=rc, n_init=3, random_state=0).fit(bc.data); print(' 30 feat reg', rc, 'ARI', round(ari(yb, gg.predict(bc.data)), 3), 'score', round(gg.score(bc.data), 2))
    except Exception as e: print(' 30 feat reg', rc, type(e).__name__)
print('=== 6-3 digits 0, 3, 4 on two principal components')
dg = load_digits(); s3 = np.isin(dg.target, [0, 3, 4]); Xd, yd = dg.data[s3], dg.target[s3]
pca = PCA(2, random_state=0).fit(Xd); Zd = pca.transform(Xd); print(' n', len(Xd), 'ratio', np.round(pca.explained_variance_ratio_, 3))
gd = G(3, n_init=5, random_state=0).fit(Zd); od = np.argsort(gd.means_[:, 0])
print(' weights', np.round(gd.weights_[od], 3), 'means', np.round(gd.means_[od], 2).tolist())
print(' ARI gmm', round(ari(yd, gd.predict(Zd)), 3), 'kmeans', round(ari(yd, __import__('sklearn.cluster', fromlist=['KMeans']).KMeans(3, n_init=10, random_state=0).fit_predict(Zd)), 3))
b = [G(K, n_init=5, random_state=0).fit(Zd).bic(Zd) for K in range(1, 7)]; print(' bic', np.round(b, 1), 'argmin', np.argmin(b)+1)
LJ = gd._estimate_weighted_log_prob(Zd)[:, od]; P = gd.predict_proba(Zd)[:, od]
ent = -(P * np.log(np.clip(P, 1e-300, 1))).sum(1); idx = [0, int(np.argsort(ent)[-1]), int(np.argsort(ent)[-2]), 5]
rows = []
for i in idx:
    lr = np.round(LJ[i], 2); lse = logsumexp(lr)
    print(' image', i, 'digit', yd[i], 'z', np.round(Zd[i], 2), 'logjoint', lr, 'ln p', round(lse, 3), 'r', np.round(np.exp(lr - lse), 3), 'exact r', np.round(P[i], 3))
    rows.append([i, yd[i], *np.round(Zd[i], 2), *lr])
pd.DataFrame(rows, columns=['row', 'digit', 'z1', 'z2', 'lj1', 'lj2', 'lj3']).to_csv(os.path.join(D, 'p6_3_digits_logjoint.csv'), index=False)
print(' uncertain (max r<0.9)', int((P.max(1) < 0.9).sum()))
for ct in ['full', 'tied', 'diag', 'spherical']:
    gg = G(3, covariance_type=ct, n_init=5, random_state=0).fit(Zd); print(' ', ct, 'ARI', round(ari(yd, gg.predict(Zd)), 3), 'bic', round(gg.bic(Zd), 1), 'npar', gg._n_parameters())
Zs, ls = gd.sample(6); print(' sample ok', Zs.shape, 'reconstructed pixel range', round(pca.inverse_transform(Zs).min(), 1), round(pca.inverse_transform(Zs).max(), 1))
print('=== added parts')
gt = G(2, covariance_type='tied', n_init=10, random_state=0).fit(X); print(' 6-1f tied bic', round(gt.bic(X), 2), 'means', np.round(np.sort(gt.means_.ravel()), 1), 'sd', round(float(np.sqrt(gt.covariances_.ravel()[0])), 1), 'w', np.round(gt.weights_, 3))
mm = np.sort(gt.means_.ravel()); s2 = float(gt.covariances_.ravel()[0]); ww = gt.weights_[np.argsort(gt.means_.ravel())]
print('   r=0.5 at x =', round((mm.sum()/2 + s2*np.log(ww[0]/ww[1])/(mm[1]-mm[0])), 1))
print(' 6-1g init at period means n_iter', gi.n_iter_, 'lower bound', round(gi.lower_bound_, 4), ' n_init10 lower bound', round(g2.lower_bound_, 4))
ss = gb.score_samples(A); lo = np.argsort(ss)[:5]; print(' 6-2f lowest density tumors', lo, 'diag', yb[lo], np.round(A[lo], 2), np.round(ss[lo], 2))
from sklearn.cluster import KMeans
gs = G(3, covariance_type='spherical', n_init=5, random_state=0).fit(Zd); print(' 6-3f spherical vs kmeans ARI', round(ari(gs.predict(Zd), KMeans(3, n_init=10, random_state=0).fit_predict(Zd)), 3))
p10 = PCA(10, random_state=0).fit_transform(Xd)
for ct in ['full', 'diag']:
    gg = G(3, covariance_type=ct, n_init=5, random_state=0).fit(p10); print(' 6-3g 10 PCs', ct, 'ARI', round(ari(yd, gg.predict(p10)), 3), 'bic', round(gg.bic(p10), 1))
