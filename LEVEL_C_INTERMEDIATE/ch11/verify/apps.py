"""Section 11.7: breast cancer, diabetes (decorrelation and importance), digits (embedding)."""
import numpy as np, warnings
warnings.simplefilter('ignore')
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier,
                              RandomForestRegressor, RandomTreesEmbedding)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split
from sklearn.inspection import permutation_importance
cv = StratifiedKFold(10, shuffle=True, random_state=0)
print('--- breast cancer')
X, y = load_breast_cancer(return_X_y=True); print('shape', X.shape, 'malignant', np.sum(y == 0))
M = {'tree': DecisionTreeClassifier(random_state=0),
     'bagging': BaggingClassifier(n_estimators=100, random_state=0),
     'forest': RandomForestClassifier(random_state=0),
     'extra': ExtraTreesClassifier(random_state=0)}
for k, m in M.items(): print('%-8s CV accuracy %.4f' % (k, cross_val_score(m, X, y, cv=cv).mean()))
for k, m in [('bagging', BaggingClassifier(n_estimators=100, oob_score=True, random_state=0)),
             ('forest', RandomForestClassifier(oob_score=True, random_state=0)),
             ('extra', ExtraTreesClassifier(bootstrap=True, oob_score=True, random_state=0))]:
    print('%-8s OOB accuracy %.4f' % (k, m.fit(X, y).oob_score_))
print('--- diabetes: decorrelation by max_features (40 training sets of 200, 100 test patients)')
Xd, yd = load_diabetes(return_X_y=True)
rs = np.random.RandomState(0); perm = rs.permutation(len(yd)); te, pool = perm[:100], perm[100:]
R, B = 40, 100; TAB = []
for mf in [1.0, 0.5, 0.3, 1]:
    P = np.zeros((R, B, len(te)))
    for r in range(R):
        tr = rs.choice(pool, 200, replace=False)
        m = RandomForestRegressor(n_estimators=B, max_features=mf, random_state=r, n_jobs=4).fit(Xd[tr], yd[tr])
        P[r] = np.array([t.predict(Xd[te]) for t in m.estimators_])
    s2 = P.var(axis=(0, 1))                                    # per test point, over T and trees
    cov = np.mean([((P[:, i] - P[:, i].mean(0)) * (P[:, i + 1] - P[:, i + 1].mean(0))).mean(0) for i in range(0, B, 2)], 0)
    rho = cov.mean() / s2.mean(); S2 = s2.mean()
    vemp = P.mean(1).var(0).mean(); vpred = rho * S2 + (1 - rho) * S2 / B
    mse = ((P.mean(1) - yd[te]) ** 2).mean(); mt = ((P - yd[te]) ** 2).mean()
    m_ = max(1, int(mf * 10)) if isinstance(mf, float) else mf
    print('m=%2d  sigma2 %6.0f  rho %.3f  rho*sigma2 %5.0f  var(avg100) emp %5.0f pred %5.0f  MSE one tree %6.0f  forest %6.0f' % (m_, S2, rho, rho * S2, vemp, vpred, mt, mse))
    TAB.append((m_, S2, rho, rho * S2, vemp, vpred, mt, mse))
np.save('decor.npy', np.array(TAB))
print('--- diabetes CV R2 by max_features')
kf = KFold(10, shuffle=True, random_state=0)
for mf in [1.0, 0.5, 0.3, 1]:
    print('max_features', mf, 'R2 %.4f' % cross_val_score(RandomForestRegressor(max_features=mf, random_state=0, n_jobs=4), Xd, yd, cv=kf).mean())
print('--- diabetes: importance with two noise columns, 5 folds')
D = load_diabetes(); names = list(D.feature_names) + ['noise_c', 'noise_b']
rs = np.random.RandomState(1); Xn = np.c_[D.data, rs.normal(size=len(yd)), rs.randint(0, 2, len(yd))]
MDI, PI, TR, TE = [], [], [], []
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xn):
    m = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=4).fit(Xn[tr], yd[tr])
    MDI.append(m.feature_importances_); PI.append(permutation_importance(m, Xn[te], yd[te], n_repeats=10, random_state=0).importances_mean)
    TR.append(m.score(Xn[tr], yd[tr])); TE.append(m.score(Xn[te], yd[te]))
MDI, PI = np.mean(MDI, 0), np.mean(PI, 0)
print('R2 train %.3f test %.3f' % (np.mean(TR), np.mean(TE)))
for k, j in enumerate(np.argsort(-MDI)):
    print('%2d %-8s MDI %.3f  perm %.3f  (rank %d)  distinct %d' % (k + 1, names[j], MDI[j], PI[j], 1 + list(np.argsort(-PI)).index(j), len(np.unique(Xn[:, j]))))
np.save('imp.npy', np.c_[MDI, PI])
print('--- digits: random trees embedding')
Xg, yg = load_digits(return_X_y=True)
e = RandomTreesEmbedding(n_estimators=100, max_depth=5, random_state=0).fit(Xg); Z = e.transform(Xg)
print('embedded shape', Z.shape, 'ones per row', Z.sum(1).min(), 'nonzero fraction %.4f' % (Z.nnz / np.prod(Z.shape)))
for k, m in [('logistic on pixels', make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
             ('embedding + logistic', make_pipeline(RandomTreesEmbedding(n_estimators=100, max_depth=5, random_state=0), LogisticRegression(max_iter=5000))),
             ('random forest', RandomForestClassifier(random_state=0))]:
    print('%-22s CV accuracy %.4f' % (k, cross_val_score(m, Xg, yg, cv=cv).mean()))
