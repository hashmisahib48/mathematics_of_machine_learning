"""scikit-learn 1.9.1 facts quoted in Sections 11.2 and 11.6."""
import inspect, warnings
import numpy as np
from sklearn import ensemble, tree
from sklearn.datasets import load_breast_cancer, load_diabetes
X, y = load_breast_cancer(return_X_y=True)
for c in ['BaggingClassifier', 'BaggingRegressor', 'RandomForestClassifier', 'RandomForestRegressor', 'ExtraTreesClassifier', 'ExtraTreesRegressor', 'RandomTreesEmbedding']:
    sig = inspect.signature(getattr(ensemble, c)).parameters
    print(c, {k: v.default for k, v in sig.items() if k in ('n_estimators', 'max_features', 'bootstrap', 'max_samples', 'oob_score', 'criterion', 'max_depth', 'bootstrap_features', 'estimator', 'sparse_output')})
# same random_state -> same bootstrap samples in bagging and forest?
b = ensemble.BaggingClassifier(n_estimators=5, random_state=3).fit(X, y)
f = ensemble.RandomForestClassifier(n_estimators=5, random_state=3).fit(X, y)
print('bagging and forest draw the same samples:', all(np.array_equal(np.sort(i), np.sort(j)) for i, j in zip(b.estimators_samples_, f.estimators_samples_)))
# rows duplicated instead of weights
n = len(y); rs = np.random.RandomState(0); same = 0
for k in range(50):
    s = rs.randint(2**31 - 1); idx = np.random.RandomState(s).randint(0, n, n)
    t1 = tree.DecisionTreeClassifier(random_state=s, max_features='sqrt').fit(X, y, sample_weight=np.bincount(idx, minlength=n))
    t2 = tree.DecisionTreeClassifier(random_state=s, max_features='sqrt').fit(X[idx], y[idx])
    same += np.array_equal(t1.predict_proba(X), t2.predict_proba(X)) and np.array_equal(t1.tree_.threshold, t2.tree_.threshold)
print('weighted vs duplicated rows identical trees: %d of 50' % same)
# max_features 'sqrt' for 30 features
f = ensemble.RandomForestClassifier(n_estimators=1, random_state=0).fit(X, y); print('max_features_ sqrt(30) ->', f.estimators_[0].max_features_)
Xd, yd = load_diabetes(return_X_y=True)
r = ensemble.RandomForestRegressor(n_estimators=1, random_state=0).fit(Xd, yd); print('regressor tree max_features_', r.estimators_[0].max_features_)
e = ensemble.ExtraTreesClassifier(n_estimators=1).fit(X, y); print('extra tree class', type(e.estimators_[0]).__name__, e.estimators_[0].splitter, e.bootstrap)
# oob warning with few trees
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); ensemble.RandomForestClassifier(n_estimators=5, oob_score=True, random_state=0).fit(X, y)
    print('warning with 5 trees:', [str(x.message)[:60] for x in w])
try: ensemble.ExtraTreesClassifier(oob_score=True).fit(X, y)
except ValueError as ex: print('ET oob default:', ex)
# predict = argmax of averaged proba, not majority vote
f = ensemble.RandomForestClassifier(n_estimators=25, random_state=0, min_samples_leaf=5).fit(X, y)
P = f.predict_proba(X); V = np.mean([t.predict(X) for t in f.estimators_], 0)
print('predict == argmax proba:', np.array_equal(f.predict(X), f.classes_[P.argmax(1)]), ' disagreements with vote:', int(np.sum((V > 0.5) != (P[:, 1] > 0.5))))
# feature_importances_ = normalized mean of tree importances
fi = np.mean([t.feature_importances_ for t in f.estimators_], 0); print('fi check', abs(fi / fi.sum() - f.feature_importances_).max())
# RandomTreesEmbedding
rte = ensemble.RandomTreesEmbedding(n_estimators=10, random_state=0).fit(X); Z = rte.transform(X)
print('RTE', type(rte.estimators_[0]).__name__, rte.estimators_[0].max_features, Z.shape, Z.sum(1).min(), Z.sum(1).max(), type(Z).__name__)
print('n_leaves per tree', [t.get_n_leaves() for t in rte.estimators_])
