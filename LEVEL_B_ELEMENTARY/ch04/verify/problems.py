"""Data files and given values of Problems 4-1 to 4-3; also runs each part once to check that it can be done."""
import os, sys, warnings, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, ElasticNetCV, enet_path
from sklearn.model_selection import KFold, GroupKFold, LeaveOneOut, train_test_split
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
cv = KFold(5, shuffle=True, random_state=0); R = [0.1, 0.5, 0.7, 0.9, 0.95, 1.0]
def given(Z, y):
    n = len(y); yc = y - y.mean(); c = Z.T @ yc / n
    return n, c, np.corrcoef(Z.T), np.sqrt(yc @ yc / n)
print('=== 4-1 Grunfeld')
g = sm.datasets.grunfeld.load_pandas().data; g.to_csv(os.path.join(D, 'grunfeld.csv'), index=False)
print(g.groupby('firm')[['invest', 'value', 'capital']].mean().round(1).sort_values('invest', ascending=False))
print('corr', np.corrcoef(g[['invest', 'value', 'capital']].T.values).round(3))
Z = StandardScaler().fit_transform(g[['value', 'capital']]); y = g.invest.values
n, c, C, sy = given(Z, y); print('n', n, 'c', c.round(3), 'r12', C[0, 1].round(4), 'sd y', sy.round(3))
for rho in (1, .5): print('alpha_max', rho, (np.abs(c).max() / rho).round(3))
a = np.abs(c).max() / 0.5 / 2; print('alpha half', a)
m = ElasticNet(alpha=40, l1_ratio=0.5, tol=1e-12).fit(Z, y); print('enet alpha 40', m.coef_.round(3), round(m.intercept_, 3))
G = pd.get_dummies(g.firm, dtype=float); X13 = np.column_stack([g[['value', 'capital']].values, G.values]); Z13 = StandardScaler().fit_transform(X13)
m = ElasticNetCV(l1_ratio=R, cv=cv).fit(Z13, y); print('cv', m.alpha_, m.l1_ratio_, (m.coef_ != 0).sum())
print('=== 4-2 star98')
s = sm.datasets.star98.load_pandas().data.copy(); s.insert(0, 'PCTABOVE', 100 * s.NABOVE / (s.NABOVE + s.NBELOW))
s.to_csv(os.path.join(D, 'star98.csv'), index=False)
main = ['PCTABOVE', 'LOWINC', 'PERASIAN', 'PERBLACK', 'PERHISP', 'PERMINTE', 'AVYRSEXP', 'AVSALK', 'PERSPENK', 'PTRATIO', 'PCTAF', 'PCTCHRT', 'PCTYRRND']
print(s[main].describe().T[['mean', 'std', 'min', 'max']].round(2))
F = s.drop(columns=['PCTABOVE', 'NABOVE', 'NBELOW']); Z = StandardScaler().fit_transform(F); y = s.PCTABOVE.values
n, c, C, sy = given(Z, y); print('n', n, 'p', Z.shape[1], 'sd y', sy.round(3), 'max|c|', np.abs(c).max().round(3), F.columns[np.argmax(np.abs(c))])
j, k = list(F.columns).index('PERMINTE'), list(F.columns).index('PERMINTE_AVSAL'); print('r PERMINTE,PERMINTE_AVSAL', C[j, k].round(4))
print('bound at lambda2=0.5', (sy * np.sqrt(2 * (1 - C[j, k])) / 0.5).round(3))
Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.25, random_state=0)
m = ElasticNetCV(l1_ratio=R, cv=cv).fit(Xtr, ytr); print('cv', m.alpha_.round(4), m.l1_ratio_, (m.coef_ != 0).sum(), round(m.score(Xte, yte), 4))
print('=== 4-3 statecrime')
cr = sm.datasets.statecrime.load_pandas().data; cr.to_csv(os.path.join(D, 'statecrime.csv'))
print(cr.corr().round(2)); print(cr.loc[['District of Columbia']])
F = cr.drop(columns='violent'); Z = StandardScaler().fit_transform(F); y = cr.violent.values
n, c, C, sy = given(Z, y); print('c', dict(zip(F.columns, c.round(2))), 'sd y', sy.round(2))
print('alpha_max', (np.abs(c).max() / np.array([1, .5])).round(2))
m = ElasticNetCV(l1_ratio=R, cv=LeaveOneOut()).fit(Z, y); print('loo', round(m.alpha_, 3), m.l1_ratio_, m.coef_.round(1))
print('--- 4-3 extra parts')
for rho in (1, .5, .1):
    l1, l2 = 50 * rho, 50 * (1 - rho); print('murder alone alpha 50 rho', rho, np.sign(178.78) * max(178.78 - l1, 0) / (1 + l2))
m = ElasticNet(alpha=20, l1_ratio=0.5).fit(Z, y); print('alpha20', m.coef_.round(2), m.n_iter_)
j, k = list(F.columns).index('murder'), list(F.columns).index('single'); print('bound', sy * np.sqrt(2 * (1 - C[j, k])) / 10, 'diff', m.coef_[j] - m.coef_[k])
print('--- extra parts 4-1, 4-2 (feasibility)')
Zg = StandardScaler().fit(g[['value', 'capital']]); m = ElasticNet(alpha=40, l1_ratio=0.5).fit(Zg.transform(g[['value', 'capital']]), g.invest)
print('4-1h pred', m.predict(Zg.transform(pd.DataFrame({'value': [1000], 'capital': [300]})))[0].round(2))
tr = g.year <= 1949
for rho in (1, .5, .1):
    sc = StandardScaler().fit(g.loc[tr, ['value', 'capital']]); mm = ElasticNetCV(l1_ratio=rho, cv=cv).fit(sc.transform(g.loc[tr, ['value', 'capital']]), g.invest[tr])
    print('4-1i', rho, round(mm.alpha_, 3), round(((mm.predict(sc.transform(g.loc[~tr, ['value', 'capital']])) - g.invest[~tr]) ** 2).mean(), 1))
for rho in (1, .5, .1): print('4-2g', rho, max(15.288 - 2 * rho, 0) / (1 + 2 * (1 - rho)))
