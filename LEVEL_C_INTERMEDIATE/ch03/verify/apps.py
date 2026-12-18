"""Numbers quoted in §3.6 and §3.7 (wine, macrodata, digits)."""
import time, warnings
import numpy as np, pandas as pd, statsmodels.api as sm, scipy.sparse as sp
from sklearn.datasets import load_digits, load_wine
from sklearn.decomposition import PCA, IncrementalPCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
X, y = load_digits(return_X_y=True)
print('digits shape', X.shape, 'zero fraction', (X == 0).mean().round(4), 'constant pixels', int((X.var(0) == 0).sum()))
for k in [None, 2, 10, 29]:
    m = PCA(k).fit(X); print('auto solver for digits, k =', k, '->', m._fit_svd_solver)
p = PCA().fit(X); print('digits lambda 1..3', p.explained_variance_[:3].round(2), 'cum 2', p.explained_variance_ratio_[:2].sum().round(4))
Z = PCA(2).fit_transform(X); print('digit 0 mean', Z[y == 0].mean(0).round(1), 'digit 4 mean', Z[y == 4].mean(0).round(1), 'digit 1', Z[y == 1].mean(0).round(1))
print('IPCA default batch_size_', IncrementalPCA(10).fit(X).batch_size_)
t = TruncatedSVD(5, algorithm='arpack').fit(sp.csr_matrix(X)); m = X.mean(0)
print('TSVD v1 . mean/|mean|', (t.components_[0] @ m / np.linalg.norm(m)).round(5), 'TSVD ratios', t.explained_variance_ratio_.round(4))
print('PCA ratios 1-4', p.explained_variance_ratio_[:4].round(4))
# ---- wine
W, yw = load_wine(return_X_y=True); names = load_wine().feature_names
pr = PCA().fit(W); print('wine raw ratio', pr.explained_variance_ratio_[:2].round(5), 'comp1 largest', names[np.argmax(np.abs(pr.components_[0]))], np.abs(pr.components_[0]).max().round(5))
sd = W.std(0, ddof=1); print('wine sd proline', sd[12].round(1), 'magnesium', sd[4].round(2), 'smallest sd', names[np.argmin(sd)], sd.min().round(3))
Zs = StandardScaler().fit_transform(W); ps = PCA().fit(Zs)
print('wine std lambda', ps.explained_variance_.round(3)); print('wine std ratio', ps.explained_variance_ratio_.round(4)); print('cum', np.cumsum(ps.explained_variance_ratio_).round(4))
print('lambda sum', ps.explained_variance_.sum().round(4), 'n/(n-1)*13', (178 / 177 * 13))
print('Kaiser lambda>1:', int((ps.explained_variance_ > 1).sum()), 'k(0.8)', PCA(0.8).fit(Zs).n_components_)
L1 = pd.Series(ps.components_[0], index=names).sort_values(); print('PC1 loadings', L1.round(3).to_dict())
L2 = pd.Series(ps.components_[1], index=names).sort_values(); print('PC2 loadings', L2.round(3).to_dict())
Zw = ps.transform(Zs)[:, :2]; print('class means PC1 PC2', [Zw[yw == k].mean(0).round(2) for k in range(3)])
# ---- macrodata
d = sm.datasets.macrodata.load_pandas().data
g = pd.DataFrame({c: 100 * np.log(d[c]).diff() for c in ['realgdp', 'realcons', 'realinv', 'realgovt', 'realdpi', 'cpi', 'm1']})
g['unemp'] = d['unemp'].diff(); g['tbilrate'] = d['tbilrate'].diff()
g.index = [f"{int(a)}Q{int(b)}" for a, b in zip(d.year, d.quarter)]; g = g.dropna()
print('macro', g.shape, g.index[0], g.index[-1])
pm = PCA().fit(StandardScaler().fit_transform(g))
print('macro ratio', pm.explained_variance_ratio_.round(4)); print('macro lambda', pm.explained_variance_.round(3))
print('PC1 loadings', dict(zip(g.columns, pm.components_[0].round(3))))
print('PC2 loadings', dict(zip(g.columns, pm.components_[1].round(3))))
s = pm.transform(StandardScaler().fit_transform(g))[:, 0]; o = np.argsort(s)
print('lowest PC1', list(zip(g.index[o[:6]], s[o[:6]].round(2)))); print('corr PC1 gdp growth', np.corrcoef(s, g.realgdp)[0, 1].round(3))
L = d[['realgdp', 'realcons', 'realinv', 'realgovt', 'realdpi', 'cpi', 'm1', 'pop']]
print('levels ratio', PCA().fit(StandardScaler().fit_transform(L)).explained_variance_ratio_[:2].round(4))
g.to_csv('../data/macro_growth.csv', float_format='%.6f')
