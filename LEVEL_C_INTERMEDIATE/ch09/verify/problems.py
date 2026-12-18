"""Data and checks of Problems 9-1 to 9-3."""
import sys, os, warnings, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn import svm
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
HERE = os.path.dirname(os.path.abspath(__file__)); D = lambda f: os.path.join(HERE, '..', 'data', f)
sys.path.insert(0, os.path.join(HERE, '..', 'code')); from svr import SVR as OwnSVR
print('== 9-1 wine')
wi = load_wine(); j = [list(wi.feature_names).index(c) for c in ['alcohol', 'flavanoids']]
Z = StandardScaler().fit_transform(wi.data[:, j]); yw = wi.target
rows = [0, 59, 130, 70, 170]
T = pd.DataFrame({'wine': rows, 'cultivar': yw[rows], 'alcohol': wi.data[rows, j[0]], 'flavanoids': wi.data[rows, j[1]],
                  'z_alc': Z[rows, 0].round(2), 'z_flav': Z[rows, 1].round(2)}); print(T); T.to_csv(D('p9_1_wines.csv'), index=False)
m = svm.SVC().fit(Z, yw); print('gamma', m._gamma, 'n_support', m.n_support_, 'dual', m.dual_coef_.shape)
o = svm.SVC(decision_function_shape='ovo').fit(Z, yw); print('ovo f', o.decision_function(Z[rows]).round(3), 'pred', m.predict(Z[rows]))
zr = T[['z_alc', 'z_flav']].values
K = np.exp(-0.5 * ((zr[:, None] - zr[None]) ** 2).sum(-1)); print('K rbf (rounded z)\n', K.round(4))
P = (0.5 * zr @ zr.T + 1) ** 2; print('poly\n', P.round(4))
phi = lambda x, g=0.5, r=1: np.array([r, np.sqrt(2*g*r)*x[0], np.sqrt(2*g*r)*x[1], g*x[0]**2, np.sqrt(2)*g*x[0]*x[1], g*x[1]**2])
print('phi0', phi(zr[0]).round(4), 'phi1', phi(zr[1]).round(4), 'dot', phi(zr[0]) @ phi(zr[1]))
cv = StratifiedKFold(10, shuffle=True, random_state=0)
for k in ['linear', 'poly', 'rbf', 'sigmoid']: print(k, cross_val_score(svm.SVC(kernel=k), Z, yw, cv=cv).mean().round(4))
g = GridSearchCV(svm.SVC(), {'C': [0.1, 1, 10, 100], 'gamma': [0.01, 0.1, 1, 10]}, cv=cv).fit(Z, yw); print('grid', g.best_params_, round(g.best_score_, 4))
print('all 13', cross_val_score(make_pipeline(StandardScaler(), svm.SVC()), wi.data, yw, cv=cv).mean().round(4))
print('== 9-2 spector')
sp = sm.datasets.spector.load_pandas().data; Xs = sp[['GPA', 'TUCE', 'PSI']].values; ys = sp.GRADE.values.astype(int)
print('n', len(ys), 'improved', ys.sum(), 'nu max', 2 * min(ys.sum(), len(ys) - ys.sum()) / len(ys))
Zs = StandardScaler().fit_transform(Xs)
c = CalibratedClassifierCV(svm.SVC(), ensemble=False).fit(Zs, ys); cal = c.calibrated_classifiers_[0].calibrators[0]
f = svm.SVC().fit(Zs, ys).decision_function(Zs); Pc = c.predict_proba(Zs)[:, 1]
print('a %.3f b %.3f f* %.3f' % (cal.a_, cal.b_, -cal.b_ / cal.a_), 'disagree', np.sum((Pc > 0.5) != (f > 0)))
rs = [0, 4, 13, 19, 24, 31]
T2 = pd.DataFrame({'student': [r + 1 for r in rs], 'GPA': sp.GPA.values[rs], 'TUCE': sp.TUCE.values[rs].astype(int), 'PSI': sp.PSI.values[rs].astype(int),
                   'GRADE': ys[rs], 'f': f[rs].round(3)}); print(T2); T2.to_csv(D('p9_2_students.csv'), index=False)
af, bf = round(cal.a_, 3), round(cal.b_, 3); print('P by hand from rounded', (1 / (1 + np.exp(af * T2.f + bf))).round(3).values, 'sklearn', Pc[rs].round(3))
for nu in [0.2, 0.4, 0.6]:
    n = svm.NuSVC(nu=nu, tol=1e-8).fit(Zs, ys); mg = np.where(ys == 1, 1, -1) * n.decision_function(Zs)
    print(' nu', nu, 'SVs', len(n.support_), 'margin err', np.sum(mg < 1 - 1e-4), "Ceq %.4f" % abs(n.dual_coef_).max())
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for r in range(3):
        q = svm.SVC(probability=True, random_state=r).fit(Zs, ys); print(' libsvm rs', r, q.probA_.round(3), q.probB_.round(3), 'disagree', np.sum((q.predict_proba(Zs)[:, 1] > 0.5) != (q.predict(Zs) == 1)))
print(' logistic', LogisticRegression().fit(Zs, ys).predict_proba(Zs[rs])[:, 1].round(3))
print('== 9-3 stackloss')
st = sm.datasets.stackloss.load_pandas().data; Xt = st[['AIRFLOW', 'WATERTEMP', 'ACIDCONC']].values; yt = st.STACKLOSS.values
r = svm.SVR(kernel='linear', C=1, epsilon=1, tol=1e-8).fit(Xt, yt); print('w', r.coef_.round(4), 'b', r.intercept_.round(4), 'nSV', len(r.support_))
beta = np.zeros(21); beta[r.support_] = r.dual_coef_[0]
w3, b3 = r.coef_[0].round(3), round(r.intercept_[0], 2); fr = Xt @ w3 + b3
idx = [0, 2, 3, 8, 13, 20]
T3 = pd.DataFrame({'run': [i + 1 for i in idx], 'airflow': Xt[idx, 0].astype(int), 'watertemp': Xt[idx, 1].astype(int), 'acidconc': Xt[idx, 2].astype(int), 'stackloss': yt[idx].astype(int)})
print(T3); T3.to_csv(D('p9_3_runs.csv'), index=False)
print('f rounded coef', fr[idx].round(3), 'res', (yt - fr)[idx].round(3), 'exact res', (yt - r.predict(Xt))[idx].round(3), 'beta', beta[idx].round(3))
print('eps-loss sum listed', np.maximum(0, abs(yt - fr)[idx] - 1).sum().round(3))
o = OwnSVR(kernel='linear', C=1, epsilon=1, tol=1e-8).fit(Xt, yt); print('own', abs(o.predict(Xt) - r.predict(Xt)).max(), np.array_equal(o.support_, r.support_))
loo = LeaveOneOut()
print('LOO MAE ols', -cross_val_score(LinearRegression(), Xt, yt, cv=loo, scoring='neg_mean_absolute_error').mean().round(3),
      'svr lin', -cross_val_score(svm.SVR(kernel='linear', C=1, epsilon=1), Xt, yt, cv=loo, scoring='neg_mean_absolute_error').mean().round(3))
print('== extra part checks')
from sklearn.metrics.pairwise import rbf_kernel
ns = np.r_[0, np.cumsum(m.n_support_)]; Kx = rbf_kernel(Z[[70]], m.support_vectors_, gamma=0.5)
f01 = Kx[:, ns[0]:ns[1]] @ m.dual_coef_[0, ns[0]:ns[1]] + Kx[:, ns[1]:ns[2]] @ m.dual_coef_[0, ns[1]:ns[2]] + m.intercept_[0]
print('9-1d f01 wine70', f01.round(3))
pm = svm.SVC(kernel='poly', degree=2, gamma=0.5, coef0=1).fit(Z, yw); ns = np.r_[0, np.cumsum(pm.n_support_)]
F = np.array([phi(x) for x in pm.support_vectors_]); c = np.r_[pm.dual_coef_[0, ns[0]:ns[1]], pm.dual_coef_[0, ns[1]:ns[2]]]
w01 = c @ F[ns[0]:ns[2]]; print('9-1f w01', w01.round(4), 'check f', (w01 @ phi(Z[70]) + pm.intercept_[0]).round(4), pm.decision_function(Z[[70]]).round(4) if pm.decision_function_shape == 'ovo' else svm.SVC(kernel='poly', degree=2, gamma=0.5, coef0=1, decision_function_shape='ovo').fit(Z, yw).decision_function(Z[[70]]).round(4))
for k, C in [('linear', 0.1), ('linear', 1), ('linear', 10), ('rbf', 0.1), ('rbf', 1), ('rbf', 10)]:
    print('9-2f', k, C, cross_val_score(svm.SVC(kernel=k, C=C), Zs, ys, cv=LeaveOneOut()).sum())
for nu in [0.2, 0.5, 0.8]:
    q = svm.NuSVR(kernel='linear', nu=nu, C=1, tol=1e-8).fit(Xt, yt); rr = yt - q.predict(Xt); bb = np.zeros(21); bb[q.support_] = q.dual_coef_[0]
    fr_ = (abs(bb) > 1e-8) & (abs(bb) < 1 - 1e-8); e_ = abs(rr[fr_]).mean() if fr_.any() else np.nan
    print('9-3c nu', nu, 'SV frac', len(q.support_) / 21, 'eps', round(e_, 3), 'outside', np.mean(abs(rr) > e_ + 1e-4))
Zt = StandardScaler().fit_transform(Xt)
print('9-3d LOO MAE rbf', -cross_val_score(make_pipeline(StandardScaler(), svm.SVR(C=10, epsilon=1)), Xt, yt, cv=loo, scoring='neg_mean_absolute_error').mean().round(3))
print('9-3e half w2', 0.5 * (w3 @ w3), 'sum', 0.5 * (w3 @ w3) + np.maximum(0, abs(yt - fr)[idx] - 1).sum())
for e in [0, 2, 4]:
    q = svm.SVR(kernel='linear', C=1, epsilon=e, tol=1e-8).fit(Xt, yt); print('9-3f eps', e, 'nSV', len(q.support_), '|w| %.3f' % np.linalg.norm(q.coef_), 'MAE %.3f' % abs(yt - q.predict(Xt)).mean())
q = svm.SVR(C=10, epsilon=1).fit(Zt, yt); rr = yt - q.predict(Zt); print('9-3g rbf SV runs', q.support_ + 1, 'outside', np.flatnonzero(abs(rr) > 1 + 1e-6) + 1, 'MAE %.3f' % abs(rr).mean(), 'lin MAE %.3f' % abs(yt - r.predict(Xt)).mean())
