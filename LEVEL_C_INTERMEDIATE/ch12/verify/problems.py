"""Problems 12-1 to 12-3: data tables and every part checked by script."""
import numpy as np, warnings, os
warnings.simplefilter('ignore')
import statsmodels.api as sm
from sklearn.datasets import load_wine
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split, cross_val_predict
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
print('=== 12-1 wine')
W = load_wine(); X, y = W.data, W.target; names = W.feature_names; print(X.shape, np.bincount(y))
c = AdaBoostClassifier(n_estimators=200, random_state=0).fit(X, y)
rows = []
for m in range(5):
    t = c.estimators_[m].tree_; f = t.feature[0]
    rows.append((m + 1, names[f], round(t.threshold[0], 3), round(c.estimator_errors_[m], 4), round(c.estimator_weights_[m], 4)))
    print('  ', rows[-1], 'leaf classes', [int(np.argmax(t.value[k])) for k in (1, 2)])
open(os.path.join(D, 'p12_1_wine_rounds.csv'), 'w').write('round,feature,threshold,error,weight\n' + '\n'.join(','.join(map(str, r)) for r in rows) + '\n')
e = c.estimator_errors_[:5]; print('  alpha by formula', np.log((1 - e) / e) + np.log(2), 'binary formula', 0.5 * np.log((1 - e) / e))
print('  exp(alpha)', np.exp(c.estimator_weights_[:3]), 'wrong share after update (K-1)/K', 2 / 3)
# check the share by redoing the weights
w = np.ones(178) / 178
for m in range(3):
    wrong = c.estimators_[m].predict(X) != y; w = w * np.exp(c.estimator_weights_[m] * wrong); w /= w.sum(); print('   round', m + 1, 'share of wrong after update', w[wrong].sum())
print('  train acc after 1..5 rounds', [np.mean(p == y) for p, _ in zip(c.staged_predict(X), range(5))])
Xa, Xb, ya, yb = train_test_split(X, y, stratify=y, random_state=0)
for nu in [1.0, 0.5, 0.1]:
    cc = AdaBoostClassifier(n_estimators=300, learning_rate=nu, random_state=0).fit(Xa, ya)
    acc = [np.mean(p == yb) for p in cc.staged_predict(Xb)]
    print(f'  nu={nu} test acc at 10,50,100,300: {acc[9]:.4f} {acc[49]:.4f} {acc[99]:.4f} {acc[-1]:.4f} max {max(acc):.4f} first at {int(np.argmax(acc)) + 1}; M fitted {len(cc.estimators_)}')
cv = StratifiedKFold(10, shuffle=True, random_state=0)
for d in [1, 2]:
    s = cross_val_score(AdaBoostClassifier(DecisionTreeClassifier(max_depth=d), n_estimators=100, random_state=0), X, y, cv=cv); print(f'  cv depth {d}: {s.mean():.4f}')
s = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=cv); print(f'  cv logistic: {s.mean():.4f}')
cs = AdaBoostClassifier(n_estimators=200, random_state=0).fit(StandardScaler().fit_transform(X), y)
print('  standardized: same predictions', np.array_equal(cs.predict(StandardScaler().fit(X).transform(X)), c.predict(X)), 'same weights', np.abs(cs.estimator_weights_ - c.estimator_weights_).max())
fi = c.feature_importances_; o = np.argsort(fi)[::-1][:3]; print('  top importances', [(names[i], round(fi[i], 3)) for i in o])
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from adaboost import AdaBoostClassifier as Own
ow = Own(n_estimators=200, random_state=0).fit(X, y); print('  own vs sklearn alpha', np.abs(ow.estimator_weights_ - c.estimator_weights_).max(), 'pred differ', np.sum(ow.predict(X) != c.predict(X)))

print('=== 12-2 fair')
F = sm.datasets.fair.load_pandas().data; yb_ = (F.affairs > 0).astype(int).values; Xf = F.drop(columns='affairs'); fn = list(Xf.columns); Xf = Xf.values
print('  n', len(yb_), 'share affairs', yb_.mean(), yb_.sum())
Xa, Xb, ya, yb = train_test_split(Xf, yb_, stratify=yb_, random_state=0); print('  split', len(ya), len(yb))
c = AdaBoostClassifier(n_estimators=300, random_state=0).fit(Xa, ya)
rows = []
for m in range(5):
    t = c.estimators_[m].tree_; f = t.feature[0]; e = c.estimator_errors_[m]
    rows.append((m + 1, fn[f], round(t.threshold[0], 2), round(e, 4), round(c.estimator_weights_[m], 4)))
    print('  ', rows[-1], 'classic alpha', 0.5 * np.log((1 - e) / e), 'leaf classes', [int(np.argmax(t.value[k])) for k in (1, 2)])
open(os.path.join(D, 'p12_2_fair_rounds.csv'), 'w').write('round,feature,threshold,error,weight\n' + '\n'.join(','.join(map(str, r)) for r in rows) + '\n')
e = c.estimator_errors_; b = np.cumprod(2 * np.sqrt(e * (1 - e)))
print('  bound after 1..5', b[:5], 'after 300', b[-1])
tr = [np.mean(p != ya) for p in c.staged_predict(Xa)]; te = [np.mean(p != yb) for p in c.staged_predict(Xb)]
for M in [1, 5, 20, 50, 100, 300]: print(f'   M={M} train {tr[M-1]:.4f} test {te[M-1]:.4f} bound {b[M-1]:.4f}')
print('  majority test error', yb.mean(), 'min test', min(te), 'at', int(np.argmin(te)) + 1)
print('  eps rounds 100..300 range', e[99:].min(), e[99:].max())
lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xa, ya)
for nm, mm in [('ada', c), ('logreg', lr)]:
    p = mm.predict_proba(Xb)[:, 1]; print(f'  {nm}: test err {np.mean((p > 0.5) != yb):.4f} logloss {log_loss(yb, p):.4f} brier {brier_score_loss(yb, p):.4f} proba range {p.min():.3f} {p.max():.3f}')
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for M in [50, 200]:
    for nu in [1.0, 0.3, 0.1]:
        s = cross_val_score(AdaBoostClassifier(n_estimators=M, learning_rate=nu, random_state=0), Xf, yb_, cv=cv); print(f'  cv M={M} nu={nu}: {s.mean():.4f}')
# weighted error of learner m under updated weights is 1/2 (nu = 1)
w = np.ones(len(ya)) / len(ya)
for m in range(3):
    wrong = c.estimators_[m].predict(Xa) != ya; w = w * np.exp(c.estimator_weights_[m] * wrong); w /= w.sum(); print('   learner', m + 1, 'error under new weights', w[wrong].sum())

print('=== 12-3 engel')
E = sm.datasets.engel.load_pandas().data; xi = E.income.values[:, None]; yf = E.foodexp.values; print('  n', len(yf), 'income range', xi.min(), xi.max(), 'food range', yf.min(), yf.max())
r = AdaBoostRegressor(n_estimators=100, random_state=0).fit(xi, yf)
h1 = r.estimators_[0].predict(xi); err = np.abs(h1 - yf); Dm = err.max(); print('  learner 1 max error', Dm, 'at income', xi[np.argmax(err), 0], 'food', yf[np.argmax(err)], 'Lbar', r.estimator_errors_[0], 'alpha', r.estimator_weights_[0], 'M', len(r.estimators_))
idx = [0, 50, 100, 150, 200]
for i in idx: print('   hh', i + 1, 'income', round(xi[i, 0], 1), 'food', round(yf[i], 1), 'h1', round(h1[i], 1), '|e|', round(err[i], 1), 'L lin', round(err[i] / Dm, 4), 'sq', round((err[i] / Dm) ** 2, 4), 'exp', round(1 - np.exp(-err[i] / Dm), 4))
open(os.path.join(D, 'p12_3_engel_households.csv'), 'w').write('household,income,foodexp,prediction_learner1\n' + '\n'.join(f'{i + 1},{xi[i, 0]:.1f},{yf[i]:.1f},{h1[i]:.1f}' for i in idx) + '\n')
Lb = r.estimator_errors_[0]; beta = Lb / (1 - Lb); print('  beta', beta, 'alpha', np.log(1 / beta))
for i in idx: L = err[i] / Dm; print('   multiplier', i + 1, beta ** (1 - L))
# weighted median at income 1000 from first five learners
q = np.array([[1000.0]]); P5 = np.array([est.predict(q)[0] for est in r.estimators_[:5]]); A5 = r.estimator_weights_[:5]
print('  income 1000 five learners', np.round(P5, 1), np.round(A5, 4))
o = np.argsort(P5); cdf = np.cumsum(A5[o]); print('   sorted', np.round(P5[o], 1), 'cdf', np.round(cdf, 4), 'half', cdf[-1] / 2, 'median', P5[o][np.argmax(cdf >= cdf[-1] / 2)], 'staged 5', list(r.staged_predict(q))[4], 'mean', (P5 * A5).sum() / A5.sum())
kf = KFold(10, shuffle=True, random_state=0)
mods = {'ols': LinearRegression(), 'tree3': DecisionTreeRegressor(max_depth=3, random_state=0)}
for loss in ['linear', 'square', 'exponential']: mods[loss] = AdaBoostRegressor(n_estimators=100, loss=loss, random_state=0)
for k, m in mods.items():
    s = cross_val_score(m, xi, yf, cv=kf, scoring='neg_mean_absolute_error'); s2 = cross_val_score(m, xi, yf, cv=kf); print(f'  {k:12s} MAE {-s.mean():.2f} R2 {s2.mean():.4f}')
for loss in ['linear', 'square', 'exponential']:
    rr = AdaBoostRegressor(n_estimators=100, loss=loss, random_state=0).fit(xi, yf); print('  fit all', loss, 'M', len(rr.estimators_), 'distinct predictions on grid', len(np.unique(rr.predict(np.linspace(xi.min(), xi.max(), 2000)[:, None]))))
# weighted mean instead of weighted median
P = np.array([est.predict(xi) for est in r.estimators_]); a = r.estimator_weights_[:len(r.estimators_)]
print('  train MAE median', np.mean(np.abs(r.predict(xi) - yf)), 'weighted mean', np.mean(np.abs(a @ P / a.sum() - yf)))
pm = np.zeros(len(yf)); pd_ = np.zeros(len(yf))
for tr_, te_ in kf.split(xi):
    rr = AdaBoostRegressor(n_estimators=100, random_state=0).fit(xi[tr_], yf[tr_]); Pp = np.array([est.predict(xi[te_]) for est in rr.estimators_]); aa = rr.estimator_weights_[:len(rr.estimators_)]
    pm[te_] = aa @ Pp / aa.sum(); pd_[te_] = rr.predict(xi[te_])
print('  cv MAE median', np.mean(np.abs(pd_ - yf)), 'weighted mean', np.mean(np.abs(pm - yf)))
