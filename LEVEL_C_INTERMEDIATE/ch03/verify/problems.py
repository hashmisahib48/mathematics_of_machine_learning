"""Every number printed in Problems 3-1 to 3-3, and the data files of the problems."""
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.decomposition import PCA, IncrementalPCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_linnerud, load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, LeaveOneOut, cross_val_predict
D = '../data/'
# ---- 3-1 Longley
l = sm.datasets.longley.load_pandas(); X = l.exog; y = l.endog
pd.concat([X, y], axis=1).to_csv(D + 'longley.csv', index=False)
print('longley', X.shape, X.columns.tolist(), 'years', int(X.YEAR.min()), int(X.YEAR.max()))
R = X.corr(); print('R'); print(R.round(3).to_string())
ev, V = np.linalg.eigh(R.values); ev = ev[::-1]; V = V[:, ::-1]
print('eig R', ev.round(4), 'sum', ev.sum().round(6), 'ratio', (ev / 6).round(4), 'cum', np.cumsum(ev / 6).round(4))
print('sqrt(l1/l6)', np.sqrt(ev[0] / ev[-1]).round(1), 'cond Z', np.linalg.cond(StandardScaler().fit_transform(X)).round(1))
v6 = V[:, -1] * np.sign(V[np.argmax(abs(V[:, -1])), -1]); print('v6', dict(zip(X.columns, v6.round(3))))
p = PCA().fit(StandardScaler().fit_transform(X)); print('sklearn ev', p.explained_variance_.round(4), 'ratio to eig R', (p.explained_variance_ / ev).round(4), '16/15', round(16 / 15, 4))
print('loadings PC1', dict(zip(X.columns, p.components_[0].round(3)))); print('loadings PC2', dict(zip(X.columns, p.components_[1].round(3))))
loo = LeaveOneOut()
for k in range(1, 7):
    m = make_pipeline(StandardScaler(), PCA(k), LinearRegression()); pr = cross_val_predict(m, X, y, cv=loo)
    print('PCR k', k, 'LOO RMSE', np.sqrt(((y - pr) ** 2).mean()).round(1))
pr = cross_val_predict(LinearRegression(), X, y, cv=loo); print('OLS LOO RMSE', np.sqrt(((y - pr) ** 2).mean()).round(1))
print('TOTEMP mean, sd', y.mean().round(1), y.std(ddof=1).round(1))
# ---- 3-2 Linnerud
L = load_linnerud(); Dl = pd.DataFrame(np.c_[L.data, L.target], columns=L.feature_names + L.target_names); Dl.to_csv(D + 'linnerud.csv', index=False)
print('linnerud means', Dl.mean().round(2).tolist()); print('sd', Dl.std(ddof=1).round(2).tolist()); print('min', Dl.min().tolist(), 'max', Dl.max().tolist())
E = Dl[['Chins', 'Situps', 'Jumps']]; Re = E.corr(); print('R exercises'); print(Re.round(3).to_string())
v = np.array([0.563, 0.613, 0.554]); R3 = Re.values.round(3); print('Rv', (R3 @ v).round(4), 'quotients', (R3 @ v / v).round(3), 'vTRv', (v @ R3 @ v).round(3), 'ratio', (v @ R3 @ v / 3).round(3))
e3 = np.linalg.eigvalsh(Re.values)[::-1]; print('eig R exercises', e3.round(4), (e3 / 3).round(4))
pr_ = PCA().fit(E); print('raw exercise ratio', pr_.explained_variance_ratio_.round(4), 'v1', pr_.components_[0].round(3))
Z = StandardScaler().fit_transform(Dl); p6 = PCA().fit(Z); print('six ratio', p6.explained_variance_ratio_.round(4))
print('PC1', dict(zip(Dl.columns, p6.components_[0].round(3)))); print('PC2', dict(zip(Dl.columns, p6.components_[1].round(3))))
W = PCA(whiten=True).fit_transform(Z); d2 = (W ** 2).sum(1); M = np.einsum('ij,jk,ik->i', Z, np.linalg.inv(np.cov(Z.T)), Z)
print('whitened = Mahalanobis', np.abs(d2 - M).max() < 1e-10); o = np.argsort(-d2); print('farthest men', (o[:3] + 1).tolist(), d2[o[:3]].round(2))
for b in [5, 10]:
    ip = IncrementalPCA(2, batch_size=b).fit(Z); print('IPCA batch', b, ip.explained_variance_.round(4), 'PCA', PCA(2).fit(Z).explained_variance_.round(4))
# ---- 3-3 breast cancer
B = load_breast_cancer(); Xb, yb = B.data, B.target; Zb = StandardScaler().fit_transform(Xb); pb = PCA().fit(Zb)
print('bc counts', np.bincount(yb), B.target_names.tolist())
print('bc ratio 1-6', pb.explained_variance_ratio_[:6].round(4), 'cum', np.cumsum(pb.explained_variance_ratio_)[:10].round(4))
pd.DataFrame({'component': range(1, 31), 'ratio': pb.explained_variance_ratio_.round(6)}).to_csv(D + 'cancer_pca_ratios.csv', index=False)
pr2 = PCA().fit(Xb); print('bc raw ratio', pr2.explained_variance_ratio_[:2].round(4), B.feature_names[np.argmax(abs(pr2.components_[0]))], abs(pr2.components_[0]).max().round(4))
print('sd mean area, worst area', Xb[:, 3].std(ddof=1).round(1), Xb[:, 23].std(ddof=1).round(1))
cv = StratifiedKFold(5, shuffle=True, random_state=0); K = [1, 2, 3, 5, 7, 10, 20, 30]
for w in [False, True]:
    a = [cross_val_score(make_pipeline(StandardScaler(), PCA(k, whiten=w), LogisticRegression(max_iter=5000)), Xb, yb, cv=cv).mean().round(4) for k in K]
    print('whiten', w, dict(zip(K, a)))
print('no PCA', cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), Xb, yb, cv=cv).mean().round(4))
ip = IncrementalPCA(5, batch_size=100).fit(Zb); print('IPCA 100', ip.explained_variance_.round(3), 'PCA', pb.explained_variance_[:5].round(3))
t = TruncatedSVD(5, algorithm='arpack').fit(Zb); print('TSVD on standardized vs PCA max |diff| of |components|', np.abs(np.abs(t.components_) - np.abs(pb.components_[:5])).max() < 1e-12, 'sv', t.singular_values_.round(3))
# ---- added parts
k = 6; q = PCA(k).fit(Zb); R = q.inverse_transform(q.transform(Zb)); print('bc k=6 mse per entry', ((Zb - R) ** 2).mean().round(4), '1-cum6', (1 - np.cumsum(pb.explained_variance_ratio_)[5]).round(4))
print('bc mle k', PCA('mle').fit(Zb).n_components_, 'Kaiser', int((pb.explained_variance_ > 1).sum()))
Zl = StandardScaler().fit_transform(X); pl = PCA(2).fit(Zl); print('longley PC2 scores range years', dict(zip(X.YEAR.astype(int), pl.transform(Zl)[:, 1].round(2))))
pr6 = PCA().fit(Dl); print('linnerud six raw ratio', pr6.explained_variance_ratio_[:2].round(4), 'v1', dict(zip(Dl.columns, pr6.components_[0].round(3))))
for s in ['full', 'covariance_eigh', 'arpack', 'randomized']:
    print('bc solver', s, PCA(5, svd_solver=s, random_state=0).fit(Zb).explained_variance_ratio_.round(4))
print('bc auto ->', PCA(5).fit(Zb)._fit_svd_solver)
Z9 = StandardScaler().fit_transform(Dl.drop(index=9)); print('linnerud without man 10 ratios', PCA().fit(Z9).explained_variance_ratio_[:2].round(4), 'with', p6.explained_variance_ratio_[:2].round(4))
Zs = StandardScaler().fit_transform(X); p3 = PCA(3).fit(Zs); lr = LinearRegression().fit(p3.transform(Zs), y)
w_pcr = p3.components_.T @ lr.coef_; w_ols = LinearRegression().fit(Zs, y).coef_
print('PCR k=3 weights on standardized features', dict(zip(X.columns, w_pcr.round(0)))); print('OLS weights', dict(zip(X.columns, w_ols.round(0))))
import scipy.sparse as sps
ts = TruncatedSVD(2, algorithm='arpack').fit(sps.csr_matrix(Xb)); pu = PCA(2).fit(Xb)
ang = np.degrees(np.arccos(abs(ts.components_[0] @ pu.components_[0]))); m = Xb.mean(0)
print('bc TSVD vs PCA unscaled first component angle deg', ang.round(2), 'TSVD v1 vs mean angle', np.degrees(np.arccos(ts.components_[0] @ m / np.linalg.norm(m))).round(2), 'TSVD ratios', ts.explained_variance_ratio_.round(4))
print('mean worst area', Xb[:, 23].mean().round(1), 'mean area', Xb[:, 3].mean().round(1))
u = np.zeros(6); u[1], u[5] = 1 / np.sqrt(2), -1 / np.sqrt(2); print('Longley vTRv GNP-YEAR', (u @ X.corr().values @ u).round(5), "rounded table", (u @ X.corr().round(3).values @ u).round(4), "lambda6", np.linalg.eigvalsh(X.corr().values)[0].round(6))
