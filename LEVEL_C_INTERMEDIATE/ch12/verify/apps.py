"""Applications of §12.7: breast cancer, digits, diabetes."""
import numpy as np, warnings
warnings.simplefilter('ignore')
from sklearn.datasets import load_breast_cancer, load_digits, load_diabetes
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split
cv = StratifiedKFold(10, shuffle=True, random_state=0)
X, y = load_breast_cancer(return_X_y=True); print('cancer', X.shape, np.bincount(y))
models = {'stump': DecisionTreeClassifier(max_depth=1), 'tree3': DecisionTreeClassifier(max_depth=3, random_state=0),
          'logreg': make_pipeline(StandardScaler(), LogisticRegression())}
for M in [50, 200, 500]:
    for nu in [1.0, 0.5, 0.1]: models[f'ada M={M} nu={nu}'] = AdaBoostClassifier(n_estimators=M, learning_rate=nu, random_state=0)
for k, m in models.items(): s = cross_val_score(m, X, y, cv=cv); print(f'  {k:22s} acc {s.mean():.4f} sd {s.std():.4f}')
Xa, Xb, ya, yb = train_test_split(X, y, stratify=y, random_state=0)
c = AdaBoostClassifier(n_estimators=500, random_state=0).fit(Xa, ya)
tr = [np.mean(p != ya) for p in c.staged_predict(Xa)]; te = [np.mean(p != yb) for p in c.staged_predict(Xb)]
e = c.estimator_errors_; bound = np.cumprod(2 * np.sqrt(e * (1 - e)))
print('  split', len(ya), len(yb), 'first eps', e[:5], 'alpha', c.estimator_weights_[:3])
for M in [1, 5, 10, 20, 50, 100, 200, 500]: print(f'   M={M:3d} train {tr[M-1]:.4f} test {te[M-1]:.4f} bound {bound[M-1]:.4f}')
print('  first M with train error 0:', next((i + 1 for i, t in enumerate(tr) if t == 0), None), 'min test', min(te), 'at', int(np.argmin(te)) + 1)
print('  eps range rounds 50..500', e[49:].min(), e[49:].max(), 'mean', e[49:].mean())
fi = c.feature_importances_; names = load_breast_cancer().feature_names; o = np.argsort(fi)[::-1][:5]
print('  top features', [(names[i], round(fi[i], 3)) for i in o])
print('  distinct features used', len(set(est.tree_.feature[0] for est in c.estimators_)))
# exponential loss on the training set (binary: F = sum alpha_classic h)
h = np.array([2 * (est.predict(Xa) == 1) - 1 for est in c.estimators_]); yy = 2 * ya - 1
F = np.cumsum(0.5 * c.estimator_weights_[:, None] * h, axis=0); el = np.mean(np.exp(-yy * F), axis=1)
print('  exp loss = bound', np.abs(el - bound).max(), 'min margin at 500', (yy * F[-1] / (0.5 * c.estimator_weights_.sum())).min())
p = c.predict_proba(Xb)[:, 1]; print('  proba range test', p.min(), p.max())
print('digits')
X, y = load_digits(return_X_y=True)
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
for d in [1, 2, 3, 5]:
    for M in [100, 300]:
        m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=d), n_estimators=M, learning_rate=0.5, random_state=0)
        s = cross_val_score(m, X, y, cv=cv5); print(f'  depth {d} M={M} acc {s.mean():.4f}')
for d in [1, 3, 5]:
    s = cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), X, y, cv=cv5); print(f'  single tree depth {d} acc {s.mean():.4f}')
c1 = AdaBoostClassifier(n_estimators=300, learning_rate=1.0, random_state=0).fit(X, y)
print('  stumps nu=1 on all data: M', len(c1.estimators_), 'eps first', c1.estimator_errors_[:3], 'max eps', c1.estimator_errors_.max(), 'alpha first', c1.estimator_weights_[:3], 'alpha min', c1.estimator_weights_.min(), 'ln9', np.log(9))
print('diabetes')
X, y = load_diabetes(return_X_y=True); kf = KFold(10, shuffle=True, random_state=0)
regs = {'ols': LinearRegression(), 'tree3': DecisionTreeRegressor(max_depth=3, random_state=0)}
for loss in ['linear', 'square', 'exponential']:
    for nu in [1.0, 0.5]: regs[f'ada {loss} nu={nu}'] = AdaBoostRegressor(n_estimators=100, loss=loss, learning_rate=nu, random_state=0)
for k, m in regs.items(): s = cross_val_score(m, X, y, cv=kf); print(f'  {k:24s} R2 {s.mean():.4f}')
for loss in ['linear', 'square', 'exponential']:
    r = AdaBoostRegressor(n_estimators=100, loss=loss, random_state=0).fit(X, y); print('  fitted on all:', loss, 'M', len(r.estimators_), 'Lbar first', r.estimator_errors_[:3], 'last', r.estimator_errors_[len(r.estimators_) - 1])
