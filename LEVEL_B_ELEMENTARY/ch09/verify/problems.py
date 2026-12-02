"""Data, tables and reference numbers of Problems 9-1 to 9-3 (not printed in the book)."""
import os, numpy as np, pandas as pd, warnings
warnings.simplefilter('ignore')
import statsmodels.api as sm
from sklearn.datasets import load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L, QuadraticDiscriminantAnalysis as Q
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, LeaveOneOut
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
np.set_printoptions(precision=4, suppress=True)
# ---------------- 9-1 spector
s = sm.datasets.spector.load_pandas().data
s.to_csv(os.path.join(D, 'spector.csv'), index=False)
print('9-1 spector', s.shape, s.GRADE.value_counts().sort_index().tolist())
print(s.groupby('GRADE').agg(['mean', 'std']).round(3))
X = s[['GPA', 'TUCE']].values; y = s.GRADE.values.astype(int)
l = L(store_covariance=True).fit(X, y)
print(' means', l.means_.round(4)); print(' pooled', l.covariance_.round(4))
w = np.linalg.solve(l.covariance_, l.means_[1] - l.means_[0]); print(' w', w.round(4), 'coef_', l.coef_, l.intercept_)
z = np.array([[3.5, 25.0]]); print(' z log-odds', l.decision_function(z), l.predict_proba(z))
X3 = s[['GPA', 'TUCE', 'PSI']].values
lr = LogisticRegression(C=np.inf, max_iter=10000, tol=1e-10).fit(X3, y); l3 = L().fit(X3, y)
print(' LR coef', lr.coef_, lr.intercept_, ' LDA coef', l3.coef_, l3.intercept_)
loo = LeaveOneOut()
for n, m in [('LDA', L()), ('QDA', Q()), ('QDA.2', Q(reg_param=0.2)), ('LR', LogisticRegression(C=np.inf, max_iter=10000))]:
    print(' LOO', n, cross_val_score(m, X3, y, cv=loo).mean().round(4))
print(' priors .5', L(priors=[.5, .5]).fit(X3, y).intercept_, l3.intercept_, np.log(21/11))
# ---------------- 9-2 modechoice (wide)
m = sm.datasets.modechoice.load_pandas().data
ch = m[m.choice == 1].set_index('individual')['mode'].astype(int)
w2 = m.pivot(index='individual', columns='mode', values='gc'); w2.columns = ['gc_air', 'gc_train', 'gc_bus', 'gc_car']
t2 = m.pivot(index='individual', columns='mode', values='ttme'); t2.columns = ['ttme_air', 'ttme_train', 'ttme_bus', 'ttme_car']
base = m.groupby('individual')[['hinc', 'psize']].first()
mc = pd.concat([ch.rename('mode'), base, w2, t2.drop(columns='ttme_car')], axis=1).reset_index()
mc.to_csv(os.path.join(D, 'modechoice.csv'), index=False)
F = ['hinc', 'psize', 'gc_air', 'gc_train', 'gc_bus', 'gc_car']
X = mc[F].values; y = mc['mode'].values
print('9-2 modechoice', X.shape, np.bincount(y)[1:])
print(mc.groupby('mode')[F].mean().round(1).T)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for n, mm in [('LDA', L()), ('QDA', Q()), ('QDA.1', Q(reg_param=0.1)), ('QDA.5', Q(reg_param=0.5)), ('LDAauto', L(solver='lsqr', shrinkage='auto'))]:
    try: print(' CV', n, cross_val_score(mm, X, y, cv=cv).mean().round(4))
    except Exception as e: print(' CV', n, 'fail')
for k in range(1, 5):
    print(' mode', k, 'min eig', np.linalg.eigvalsh(np.cov(X[y == k].T, bias=True)).min().round(5), 'var psize', X[y == k, 1].var().round(3))
l = L().fit(X, y); print(' ratio', l.explained_variance_ratio_.round(4))
pri = [0.14, 0.13, 0.09, 0.64]; lp = L(priors=pri).fit(X, y)
print(' predicted counts default', np.bincount(l.predict(X))[1:], ' with priors', np.bincount(lp.predict(X), minlength=5)[1:])
print(' intercept shift', (lp.intercept_ - l.intercept_).round(4), np.log(np.array(pri) / (np.bincount(y)[1:] / 210)).round(4))
# ---------------- 9-3 digits
X, y = load_digits(return_X_y=True)
const = [int((X[y == k].var(0) == 0).sum()) for k in range(10)]
cnt = np.bincount(y)
pd.DataFrame({'digit': range(10), 'images': cnt, 'constant_pixels': const}).to_csv(os.path.join(D, 'digits_summary.csv'), index=False)
print('9-3 digits counts', cnt.tolist()); print(' constant pixels per class', const, 'overall', int((X.var(0) == 0).sum()))
l = L().fit(X, y); r = l.explained_variance_ratio_; print(' ratio', r.round(4), 'cum2', r[:2].sum().round(4))
for n, mm in [('LDA svd', L()), ('LDA auto', L(solver='lsqr', shrinkage='auto')), ('LDA 0.1', L(solver='lsqr', shrinkage=0.1)),
              ('QDA r.05', Q(reg_param=0.05)), ('QDA r.2', Q(reg_param=0.2)), ('QDA r.5', Q(reg_param=0.5))]:
    try: print(' CV', n, cross_val_score(mm, X, y, cv=cv).mean().round(4))
    except Exception as e: print(' CV', n, 'fail', str(e)[:60])
try: Q().fit(X, y)
except Exception as e: print(' QDA plain:', type(e).__name__, str(e)[:90])
# added parts: 9-1(e) pooled sds, 9-2(e) LDA predictions unchanged by standardizing, 9-3(e) smallest class
from sklearn.preprocessing import StandardScaler
print(' 9-1 pooled sd', np.sqrt([0.1589, 13.3918]).round(4))
X = mc[F].values; y = mc['mode'].values; Z = StandardScaler().fit_transform(X)
print(' 9-2 standardized LDA same predictions', bool((L().fit(X, y).predict(X) == L().fit(Z, y).predict(Z)).all()))
Xd, yd = load_digits(return_X_y=True); print(' 9-3 smallest class', np.bincount(yd).min(), 'QDA entries per class', 64 * 65 // 2)
