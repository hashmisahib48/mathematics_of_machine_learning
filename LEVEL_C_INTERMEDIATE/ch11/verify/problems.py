"""Problems 11-1 to 11-3: data tables (written to ../data) and every part checked."""
import sys, os, numpy as np, pandas as pd, warnings
from math import comb, exp
warnings.simplefilter('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import statsmodels.api as sm
from sklearn.datasets import load_wine
from sklearn.ensemble import (RandomForestClassifier, BaggingClassifier, ExtraTreesClassifier,
                              RandomForestRegressor, ExtraTreesRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
cv = StratifiedKFold(10, shuffle=True, random_state=0)
print('=== 11-1 wine')
W = load_wine(); X, y = W.data, W.target; n = len(y)
cols = ['alcohol', 'flavanoids', 'color_intensity', 'proline']; J = [W.feature_names.index(c) for c in cols]
rows = [0, 40, 60, 100, 130, 170]
T = pd.DataFrame(X[rows][:, J], columns=cols); T.insert(0, 'wine', [r + 1 for r in rows]); T['class'] = y[rows]
print(T.to_string(index=False)); T.to_csv(os.path.join(DATA, 'p11_1_wine.csv'), index=False)
q = (1 - 1 / n) ** n; print('(a) P(oob) %.4f  e^-1 %.4f  distinct %.1f  never oob B=10 %.5f' % (q, exp(-1), n * (1 - q), (1 - q) ** 10))
B = 1
while (1 - q) ** B >= 0.001: B += 1
print('    smallest B with P(never oob) < 0.001:', B)
print('(b) m = floor(sqrt(13)) =', int(np.sqrt(13)), ' P(feature available) 3/13 = %.4f  P(neither of two) = %d/%d = %.4f' % (3 / 13, comb(11, 3), comb(13, 3), comb(11, 3) / comb(13, 3)))
for Bt in [10, 25, 50, 100, 200, 500]:
    print('(c) B=%3d OOB acc %.4f' % (Bt, RandomForestClassifier(n_estimators=Bt, oob_score=True, random_state=0).fit(X, y).oob_score_))
print('(c) 10-fold CV %.4f' % cross_val_score(RandomForestClassifier(random_state=0), X, y, cv=cv).mean())
print('(d)', [(m, round(RandomForestClassifier(n_estimators=500, max_features=m, oob_score=True, random_state=0).fit(X, y).oob_score_, 4)) for m in [1, 2, 3, 5, 8, 13]])
from forest import RandomForestClassifier as Mine
a = Mine(n_estimators=500, random_state=0).fit(X, y); b = RandomForestClassifier(n_estimators=500, oob_score=True, random_state=0).fit(X, y)
pt = a.oob_decision_function_[np.arange(n), y]
print('(e) max diff', abs(a.oob_decision_function_ - b.oob_decision_function_).max(), ' wines with p(true)<0.5:', list(np.flatnonzero(pt < 0.5) + 1), np.round(pt[pt < 0.5], 3))
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
m = RandomForestClassifier(n_estimators=500, random_state=0).fit(Xa, ya); pi = permutation_importance(m, Xb, yb, n_repeats=20, random_state=0)
o1 = np.argsort(-m.feature_importances_)[:4]; o2 = np.argsort(-pi.importances_mean)[:4]
print('(f) MDI top', [(W.feature_names[j], round(m.feature_importances_[j], 3)) for j in o1]); print('    perm top', [(W.feature_names[j], round(pi.importances_mean[j], 3)) for j in o2], 'test acc', m.score(Xb, yb))
print('=== 11-2 anes96')
A = sm.datasets.anes96.load_pandas().data
F = ['popul', 'TVnews', 'selfLR', 'ClinLR', 'DoleLR', 'PID', 'age', 'educ', 'income']
Xa_, ya_ = A[F].values, A.vote.values.astype(int)
rows = [0, 100, 300, 500, 700, 900]
T = A.iloc[rows][F + ['vote']].copy(); T.insert(0, 'resp', [r + 1 for r in rows]); print(T.to_string(index=False)); T.to_csv(os.path.join(DATA, 'p11_2_anes96.csv'), index=False)
print('n', len(ya_), 'Dole', ya_.sum(), 'distinct', {f: A[f].nunique() for f in F})
g = lambda c: 1 - sum((k / sum(c)) ** 2 for k in c)
c0 = np.bincount(ya_, minlength=2); L = A.PID <= 2.5; cL = np.bincount(ya_[L], minlength=2); cR = np.bincount(ya_[~L], minlength=2)
nL, nR, N = cL.sum(), cR.sum(), len(ya_)
print('(b) root', c0, 'G %.4f' % g(c0), ' PID<=2.5 left', cL, 'right', cR, 'G_L %.4f G_R %.4f split %.4f decrease %.4f' % (g(cL), g(cR), (nL * g(cL) + nR * g(cR)) / N, g(c0) - (nL * g(cL) + nR * g(cR)) / N))
t = DecisionTreeClassifier(max_depth=1).fit(Xa_, ya_); print('    sklearn best root split', F[t.tree_.feature[0]], t.tree_.threshold[0])
MDI, PI, acc = [], [], []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xa_, ya_):
    m = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xa_[tr], ya_[tr])
    MDI.append(m.feature_importances_); PI.append(permutation_importance(m, Xa_[te], ya_[te], n_repeats=10, random_state=0).importances_mean); acc.append(m.score(Xa_[te], ya_[te]))
MDI, PI = np.mean(MDI, 0), np.mean(PI, 0)
print('(c) acc %.4f' % np.mean(acc))
for j in np.argsort(-MDI): print('    %-7s MDI %.3f perm %.4f' % (F[j], MDI[j], PI[j]))
np.save('p2imp.npy', np.c_[MDI, PI])
rs = np.random.RandomState(0); Xp = np.c_[Xa_, rs.permutation(A.popul.values)]
m = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xp, ya_); print('(d) MDI of permuted popul %.3f vs popul %.3f' % (m.feature_importances_[-1], m.feature_importances_[0]))
for k, mm in [('bagging', BaggingClassifier(n_estimators=300, oob_score=True, random_state=0)), ('forest', RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0)),
              ('extra', ExtraTreesClassifier(n_estimators=300, bootstrap=True, oob_score=True, random_state=0)), ('forest leaf5', RandomForestClassifier(n_estimators=300, min_samples_leaf=5, oob_score=True, random_state=0))]:
    print('(e) %-12s OOB %.4f' % (k, mm.fit(Xa_, ya_).oob_score_))
print('(f) logistic CV %.4f' % cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), Xa_, ya_, cv=cv).mean(), ' forest CV %.4f' % cross_val_score(RandomForestClassifier(random_state=0), Xa_, ya_, cv=cv).mean())
print('=== 11-3 engel')
E = sm.datasets.engel.load_pandas().data; x, v = E.income.values, E.foodexp.values; n = len(v)
rows = [0, 50, 100, 137, 180, 234]
T = E.iloc[rows].round(1).copy(); T.insert(0, 'household', [r + 1 for r in rows]); print(T.to_string(index=False)); T.to_csv(os.path.join(DATA, 'p11_3_engel.csv'), index=False)
xs = np.sort(x); print('income min %.1f max %.1f second %.1f third %.1f' % (xs[0], xs[-1], xs[-2], xs[-3]), 'P(threshold isolates max) %.4f' % ((xs[-1] - xs[-2]) / (xs[-1] - xs[0])))
print('    threshold at u=0.3: %.1f' % (xs[0] + 0.3 * (xs[-1] - xs[0])), ' left count', np.sum(x <= xs[0] + 0.3 * (xs[-1] - xs[0])))
# outer bootstrap: sigma2 and rho at income 1000
x0 = np.array([[1000.0], [2000.0]]); R, Bt = 100, 100; rs = np.random.RandomState(0); P = np.zeros((R, Bt, 2))
for r in range(R):
    i = rs.randint(0, n, n); f = RandomForestRegressor(n_estimators=Bt, random_state=r).fit(x[i, None], v[i])
    P[r] = np.array([t.predict(x0) for t in f.estimators_])
for k in range(2):
    s2 = P[:, :, k].var(); cov = np.mean([np.cov(P[:, i, k], P[:, i + 1, k])[0, 1] for i in range(0, Bt, 2)]); rho = cov / s2
    print('(a) x0 %.0f sigma2 %.1f rho %.3f -> B=10 %.1f B=100 %.1f limit %.1f ; emp var avg100 %.1f ; B for 5%%: %.1f' % (x0[k, 0], s2, rho, rho * s2 + (1 - rho) * s2 / 10, rho * s2 + (1 - rho) * s2 / 100, rho * s2, P[:, :, k].mean(1).var(), 20 * (1 - rho) / rho))
kf = KFold(10, shuffle=True, random_state=0); X1 = x[:, None]
for k, mm in [('forest (bagging)', RandomForestRegressor(random_state=0)), ('extra', ExtraTreesRegressor(random_state=0)),
              ('forest leaf10', RandomForestRegressor(min_samples_leaf=10, random_state=0)), ('extra leaf10', ExtraTreesRegressor(min_samples_leaf=10, random_state=0))]:
    gx = np.linspace(x.min(), x.max(), 2000)[:, None]; mm.fit(X1, v)
    print('(c,f) %-17s CV R2 %.4f  distinct predictions on grid %d' % (k, cross_val_score(mm, X1, v, cv=kf).mean(), len(np.unique(np.round(mm.predict(gx), 8)))))
for ms in [None, 0.5, 0.2]:
    for Bt in [20, 100, 500]:
        print('(d) max_samples %s B %d OOB R2 %.4f' % (ms, Bt, RandomForestRegressor(n_estimators=Bt, max_samples=ms, oob_score=True, random_state=0).fit(X1, v).oob_score_))
print('(d) extra leaf10: share of single-leaf trees', np.mean([t.tree_.node_count == 1 for t in ExtraTreesRegressor(min_samples_leaf=10, random_state=0).fit(X1, v).estimators_]))
for k, mm in [('forest', RandomForestRegressor(random_state=0)), ('extra', ExtraTreesRegressor(random_state=0))]:
    a = cross_val_score(mm, X1, v, cv=kf).mean(); b = cross_val_score(mm, np.log(X1), v, cv=kf).mean()
    pa = mm.fit(X1, v).predict(X1); pb = mm.fit(np.log(X1), v).predict(np.log(X1))
    print('(f) %-6s CV R2 income %.4f  log income %.4f  max change of training predictions %.3g' % (k, a, b, abs(pa - pb).max()))
