"""Data tables and checks of every part of Problems 10-1 to 10-3."""
import os, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.simplefilter('ignore')
from scipy import stats
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.neighbors import KernelDensity
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score, cross_val_predict, GridSearchCV, LeaveOneOut
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from krr import KernelRidge as OwnKRR
D = lambda f: os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f)
print('===== 10-1 sunspots')
d = sm.datasets.sunspots.load_pandas().data; yr = d.YEAR.values.astype(float); s = d.SUNACTIVITY.values; X = yr[:, None]
k = KernelRidge(kernel='rbf').fit(X, s)
T = pd.DataFrame({'year': yr[-6:].astype(int), 'sunspots': s[-6:], 'dual_coef': np.round(k.dual_coef_[-6:], 3)}); T.to_csv(D('p10_1_sunspots.csv'), index=False); print(T.to_string(index=False))
print('n', len(s), 'mean %.2f' % s.mean(), 'train R2 %.4f' % k.score(X, s))
print('(a) k(2009, 2008..2006)', np.round(np.exp(-np.array([1, 4, 9.])), 4))
a = T.dual_coef.values; print('f(2009) by table %.4f  f(2010) %.4f' % (a[-1] * np.exp(-1) + a[-2] * np.exp(-4) + a[-3] * np.exp(-9), a[-1] * np.exp(-4) + a[-2] * np.exp(-9) + a[-3] * np.exp(-16)))
print('    sklearn f(2009..2012)', np.round(k.predict(np.arange(2009, 2013.)[:, None]), 4), 'fitted 2006-08', np.round(s[-3:] - k.dual_coef_[-3:], 3), np.round(k.predict(X[-3:]), 3))
cen = lambda m: TransformedTargetRegressor(m, transformer=StandardScaler(with_std=False))
kc = cen(KernelRidge(kernel='rbf')).fit(X, s); print('(b) centred f(2009..2015)', np.round(kc.predict(np.arange(2009, 2016.)[:, None]), 2))
cv = KFold(10, shuffle=True, random_state=0)
print('(c)  gamma  lam  KFold  TimeSeries')
for g in [1, 0.1, 0.03, 0.01]:
    for lam in [0.01, 0.1, 1, 10]:
        m = cen(KernelRidge(kernel='rbf', gamma=g, alpha=lam))
        print('   ', g, lam, '%.3f' % cross_val_score(m, X, s, cv=cv).mean(), '%.3f' % cross_val_score(m, X, s, cv=TimeSeriesSplit(5)).mean())
print('(d) gamma 0.1 weights at 1, 3, 5.5, 11 years', np.round(np.exp(-0.1 * np.array([1, 9, 30.25, 121])), 4))
kb = cen(KernelRidge(kernel='rbf', gamma=0.1, alpha=0.01)).fit(X, s); r = s - kb.predict(X)
print('(e) KRR g.1 l.01 nonzero', np.sum(np.abs(kb.regressor_.dual_coef_) > 1e-12), 'train MAE %.2f' % np.mean(np.abs(r)))
for eps in [2, 5, 10]:
    sv = SVR(gamma=0.1, C=100, epsilon=eps).fit(X, s); print('    SVR eps', eps, 'nSV', len(sv.support_), 'MAE %.2f' % np.mean(np.abs(s - sv.predict(X))))
o = OwnKRR(alpha=1.0, kernel='rbf').fit(X, s); print('(f) own vs sklearn dual %.1e pred %.1e' % (np.abs(o.dual_coef_ - k.dual_coef_).max(), np.abs(o.predict(X) - k.predict(X)).max()))
print('===== 10-2 strikes')
st = sm.datasets.strikes.load_pandas().data; x = st.duration.values; n = len(x)
rows = [0, 7, 20, 33, 45, 60]; T2 = st.iloc[rows].reset_index().rename(columns={'index': 'strike'}); T2['strike'] += 1; T2.to_csv(D('p10_2_strikes.csv'), index=False); print(T2.to_string(index=False))
print('n', n, 'mean %.2f sd(pop) %.2f median %.1f max %.0f' % (x.mean(), x.std(), np.median(x), x.max()))
fs, fv = n ** -0.2, (3 * n / 4) ** -0.2; print('(a) scott %.4f silverman %.4f  days %.2f %.2f' % (fs, fv, fs * x.std(), fv * x.std()))
x6 = T2.duration.values.astype(float); print('(b) six: mass below 0, h=20: %.4f' % np.mean(stats.norm.cdf(-x6 / 20)), ' terms', np.round(stats.norm.cdf(-x6 / 20), 4))
print('    tophat h=10 at 10: count', np.sum(np.abs(x6 - 10) < 10), 'density %.4f' % (np.sum(np.abs(x6 - 10) < 10) / (6 * 20)),
      'sklearn %.4f' % np.exp(KernelDensity(kernel='tophat', bandwidth=10).fit(x6[:, None]).score_samples([[10.]]))[0])
z = (x - x.mean()) / x.std()
for rule in ['scott', 'silverman']:
    kd = KernelDensity(bandwidth=rule).fit(z[:, None]); h = kd.bandwidth_ * x.std()
    print('(c)', rule, 'h days %.2f' % h, 'mass<0 %.4f' % np.mean(stats.norm.cdf(-x / h)))
for ker in ['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine']:
    g = GridSearchCV(KernelDensity(kernel=ker), {'bandwidth': np.arange(2, 61, 2.)}, cv=cv).fit(x[:, None])
    fin = np.isfinite(g.cv_results_['mean_test_score']).sum(); print('(d)', ker, 'best h', g.best_params_['bandwidth'], 'score %.2f' % g.best_score_, 'finite grid points', fin)
u = np.log(x); gu = GridSearchCV(KernelDensity(), {'bandwidth': np.arange(0.05, 1.51, 0.05)}, cv=cv).fit(u[:, None]); hu = gu.best_params_['bandwidth']
ll, ll2 = [], []
gp = GridSearchCV(KernelDensity(), {'bandwidth': np.arange(2, 61, 2.)}, cv=cv).fit(x[:, None]); hp = gp.best_params_['bandwidth']
for tr, te in cv.split(x):
    ll.append(np.sum(KernelDensity(bandwidth=hu).fit(u[tr, None]).score_samples(u[te, None]) - u[te]))
    ll2.append(np.sum(KernelDensity(bandwidth=hp).fit(x[tr, None]).score_samples(x[te, None])))
print('(e) log h %.2f  CV loglik in days: log-KDE %.2f plain(h=%g) %.2f' % (hu, np.mean(ll), hp, np.mean(ll2)))
smp = np.exp(KernelDensity(bandwidth=hu).fit(u[:, None]).sample(1000, random_state=0)[:, 0])
print('(f) quantiles 10 25 50 75 90 data', np.round(np.percentile(x, [10, 25, 50, 75, 90]), 1), 'sample', np.round(np.percentile(smp, [10, 25, 50, 75, 90]), 1))
print('===== 10-3 statecrime')
sc = sm.datasets.statecrime.load_pandas().data
Z = StandardScaler().fit_transform(sc[['poverty', 'murder']]); kd = KernelDensity(bandwidth='scott').fit(Z); ls = kd.score_samples(Z)
names = ['District of Columbia', 'Mississippi', 'Louisiana', 'Maryland', 'Washington']
idx = [list(sc.index).index(s_) for s_ in names]
T3 = pd.DataFrame({'state': names, 'poverty': sc.poverty.values[idx], 'murder': sc.murder.values[idx], 'log_density': np.round(ls[idx], 3)})
T3.to_csv(D('p10_3_states.csv'), index=False); print(T3.to_string(index=False))
print('means %.3f %.3f sd(pop) %.3f %.3f' % (sc.poverty.mean(), sc.murder.mean(), sc.poverty.std(ddof=0), sc.murder.std(ddof=0)))
print('(a) scott %.4f silverman %.4f' % (51 ** (-1 / 6), (51 * 4 / 4) ** (-1 / 6)), KernelDensity(bandwidth='silverman').fit(Z).bandwidth_)
h = kd.bandwidth_; self_ = 1 / 51 / (2 * np.pi * h * h); print('(b) z DC', np.round(Z[idx[0]], 3), 'self contribution %.5f log %.3f' % (self_, np.log(self_)), 'total %.5f' % np.exp(ls[idx[0]]))
loo = np.array([KernelDensity(bandwidth=h).fit(np.delete(Z, i, 0)).score_samples(Z[i:i + 1])[0] for i in range(51)])
o = np.argsort(loo); print('(c) lowest LOO', [(sc.index[i], round(loo[i], 2)) for i in o[:5]]); o2 = np.argsort(ls); print('    lowest in-sample', [(sc.index[i], round(ls[i], 2)) for i in o2[:5]])
F = ['poverty', 'single', 'urban', 'hs_grad', 'white']; Xs = sc[F].values; ym = sc.murder.values
c = lambda r: TransformedTargetRegressor(make_pipeline(StandardScaler(), r), transformer=StandardScaler())
mae = lambda m, A, b: np.mean(np.abs(cross_val_predict(m, A, b, cv=LeaveOneOut()) - b))
print('(d) LS %.3f' % mae(make_pipeline(StandardScaler(), LinearRegression()), Xs, ym))
best = None
for g in [0.01, 0.03, 0.1, 0.3]:
    for lam in [0.1, 0.3, 1, 3]:
        e = mae(c(KernelRidge(kernel='rbf', gamma=g, alpha=lam)), Xs, ym); print('    KRR', g, lam, '%.3f' % e)
        if best is None or e < best[0]: best = (e, g, lam)
print('    best', best)
dc = sc.index != 'District of Columbia'
print('    without DC: LS %.3f KRR(best) %.3f' % (mae(make_pipeline(StandardScaler(), LinearRegression()), Xs[dc], ym[dc]), mae(c(KernelRidge(kernel='rbf', gamma=best[1], alpha=best[2])), Xs[dc], ym[dc])))
m = c(KernelRidge(kernel='rbf', gamma=best[1], alpha=best[2])).fit(Xs, ym); a = m.regressor_[-1].dual_coef_
zres = (ym - m.predict(Xs)) / ym.std(); print('(e) alpha = zres/lam', np.abs(a - zres / best[2]).max())
oo = np.argsort(-np.abs(a))[:4]; print('    largest |alpha|', [(sc.index[i], round(a[i], 3)) for i in oo])
sv = make_pipeline(StandardScaler(), SVR(gamma=best[1], C=10, epsilon=1)).fit(Xs, ym); print('    SVR C=10 eps=1 nSV', len(sv[-1].support_), 'DC SV', 8 in sv[-1].support_ or list(sc.index).index('District of Columbia') in sv[-1].support_)
print('(10-3 g) DC LOO by bandwidth')
for hh in [0.25, 0.5, 1.0]:
    lo = np.array([KernelDensity(bandwidth=hh).fit(np.delete(Z, i, 0)).score_samples(Z[i:i + 1])[0] for i in range(51)])
    r = np.argsort(lo); print('   h', hh, 'DC loo %.2f' % lo[idx[0]], 'rank', list(r).index(idx[0]) + 1, 'second lowest', sc.index[r[1]], '%.2f' % lo[r[1]])
print('(10-1 g) laplacian vs rbf, gamma 0.1, lam 0.01, 10-fold')
for ker in ['rbf', 'laplacian']:
    m = cen(KernelRidge(kernel=ker, gamma=0.1, alpha=0.01)); print('   ', ker, '%.3f' % cross_val_score(m, X, s, cv=cv).mean())
print('memory of the distance array, digits m=n=1797, d=64: %.3g bytes' % (1797 * 1797 * 64 * 8))
