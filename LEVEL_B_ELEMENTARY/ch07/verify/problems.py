"""Data files, tables and given values of Problems 7-1 to 7-3."""
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
pd.set_option('display.width', 200)
# ---- 7-1 anes96
a = sm.datasets.anes96.load_pandas().data
cols = ['PID', 'selfLR', 'logpopul', 'age', 'educ', 'income', 'TVnews']
a[cols].to_csv(os.path.join(D, 'anes96.csv'), index=False)
print('anes96', a.shape); print(a.groupby('PID')[['selfLR', 'age', 'educ', 'income']].agg(['mean']).round(2).assign(n=a.PID.value_counts().sort_index()))
F = ['logpopul', 'selfLR', 'age', 'educ', 'income']; y = a.PID.astype(int).values
Z = StandardScaler().fit_transform(a[F]); X1 = a[['selfLR']].values.astype(float)
m1 = LogisticRegression(C=1.0, tol=1e-10, max_iter=10000).fit(X1, y)
print('selfLR-only w', m1.coef_.ravel().round(4), 'b', m1.intercept_.round(4))
t = m1.coef_.ravel() * 6 + m1.intercept_; print('scores selfLR=6', t.round(3))
print('probs selfLR=6', m1.predict_proba([[6.0]]).round(4), 'pred', m1.predict([[6.0]]))
mn = sm.MNLogit(y, sm.add_constant(a[F])).fit(disp=0, maxiter=200)
sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=100000).fit(a[F], y)
dd = (sk.coef_ - sk.coef_[0])[1:]; print('MNLogit vs sk C=inf diff', np.abs(dd.T - mn.params.values[1:]).max())
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for C in (0.01, 0.1, 1, 10):
    print('anes C', C, cross_val_score(LogisticRegression(C=C), Z, y, cv=cv).mean().round(3))
print('base rate', (np.bincount(y).max() / len(y)).round(3))
# ---- 7-2 modechoice
mc = sm.datasets.modechoice.load_pandas().data
ch = mc[mc.choice == 1][['individual', 'mode', 'hinc', 'psize']].set_index('individual')
for v in ['gc', 'ttme']:
    w = mc.pivot(index='individual', columns='mode', values=v); w.columns = [f'{v}_{["air","train","bus","car"][int(c) - 1]}' for c in w.columns]
    ch = ch.join(w)
ch['mode'] = ch['mode'].astype(int); ch = ch.reset_index()
ch.to_csv(os.path.join(D, 'modechoice.csv'), index=False)
print('modechoice', ch.shape); print(ch.groupby('mode')[['hinc', 'psize', 'gc_air', 'gc_train', 'gc_bus', 'gc_car']].mean().round(1).assign(n=ch['mode'].value_counts().sort_index()))
n = len(ch); cnt = np.bincount(ch['mode'])[1:]; print('counts', cnt, 'g_b at zero', ((n / 4 - cnt) / n).round(4))
ym = ch['mode'].values
for f in (['hinc', 'psize'], ['hinc', 'psize', 'gc_air', 'gc_train', 'gc_bus', 'gc_car', 'ttme_air', 'ttme_train', 'ttme_bus']):
    Zm = StandardScaler().fit_transform(ch[f])
    print('modechoice feats', len(f), cross_val_score(LogisticRegression(), Zm, ym, cv=cv).mean().round(3))
# ---- 7-3 fair
fa = sm.datasets.fair.load_pandas().data
fa.to_csv(os.path.join(D, 'fair.csv'), index=False)
print('fair', fa.shape); print(fa.groupby('rate_marriage')[['age', 'yrs_married', 'children', 'religious', 'educ', 'affairs']].mean().round(2).assign(n=fa.rate_marriage.value_counts().sort_index()))
c = fa.rate_marriage.value_counts().sort_index().values; f = c / c.sum()
print('intercept-only log loss', -(f * np.log(f)).sum().round(4), 'ln5', np.log(5).round(4))
yf = fa.rate_marriage.astype(int).values; Zf = StandardScaler().fit_transform(fa.drop(columns='rate_marriage'))
m = LogisticRegression().fit(Zf, yf); bi = LogisticRegression(C=1e-8).fit(Zf, yf)
print('fair C=1e-8 probs', bi.predict_proba(Zf[:1]).round(4), 'freq', f.round(4))
print('fair cv acc', cross_val_score(LogisticRegression(), Zf, yf, cv=cv).mean().round(3), 'base', f.max().round(3))
print('fair cv logloss', -cross_val_score(LogisticRegression(), Zf, yf, cv=cv, scoring='neg_log_loss').mean().round(4))
# given values for Problem 7-3(g): scores of the first woman under the model of part (c), fitted to all data
print('fair woman 1', fa.iloc[0].to_dict())
print('fair scores woman 1', m.decision_function(Zf[:1]).round(3), 'p', m.predict_proba(Zf[:1]).round(4))
