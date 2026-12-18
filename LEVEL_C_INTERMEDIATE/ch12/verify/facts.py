"""Facts about AdaBoostClassifier and AdaBoostRegressor in scikit-learn 1.9.1, checked on the installed package."""
import inspect, warnings
import numpy as np, sklearn
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyRegressor
from sklearn.datasets import load_breast_cancer, load_iris, load_diabetes
print('sklearn', sklearn.__version__)
print('AdaBoostClassifier', inspect.signature(AdaBoostClassifier))
print('AdaBoostRegressor', inspect.signature(AdaBoostRegressor))
try: AdaBoostClassifier(algorithm='SAMME')
except TypeError as e: print('algorithm ->', e)
X, y = load_breast_cancer(return_X_y=True)
c = AdaBoostClassifier(random_state=0).fit(X, y)
print('default estimator_', c.estimator_, 'n_estimators', c.n_estimators, 'lr', c.learning_rate)
print('regressor default estimator_', AdaBoostRegressor().fit(*load_diabetes(return_X_y=True)).estimator_)
# binary weight = ln((1-e)/e) = 2 * classic alpha
e = c.estimator_errors_; a = c.estimator_weights_
print('binary weight vs ln((1-e)/e) max diff', np.abs(a - np.log((1 - e) / e)).max())
# decision function range and predict_proba compression
d = c.decision_function(X); print('decision range', d.min(), d.max())
D = sum(a_ * (2 * (est.predict(X) == 1) - 1) for a_, est in zip(a, c.estimators_)) / a.sum()
print('decision = 2 sum a h / sum a  diff', np.abs(d - 2 * D).max())
p = c.predict_proba(X)[:, 1]; print('proba = 1/(1+exp(-d)) diff', np.abs(p - 1 / (1 + np.exp(-d))).max(), 'max proba bound', 1 / (1 + np.exp(-2)))
print('proba range', p.min(), p.max())
# multiclass decision and proba
Xi, yi = load_iris(return_X_y=True); ci = AdaBoostClassifier(n_estimators=10, random_state=0).fit(Xi, yi)
di = ci.decision_function(Xi); print('iris decision shape', di.shape, 'row sums max', np.abs(di.sum(1)).max())
# perfect first learner: stops, weight 1, error 0
Xs = np.array([[0.], [1], [2], [3]]); ys = np.array([0, 0, 1, 1]); cs = AdaBoostClassifier(n_estimators=5).fit(Xs, ys)
print('perfect stump: n estimators', len(cs.estimators_), 'weights', cs.estimator_weights_, 'errors', cs.estimator_errors_)
# worse than random first learner raises
try: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=3).fit(np.zeros((2, 1)), [0, 1]); print('no error')
except ValueError as e: print('worse than random ->', str(e)[:70])
# estimator without sample_weight
try: AdaBoostClassifier(estimator=KNeighborsClassifier()).fit(X, y)
except ValueError as e: print('no sample_weight ->', e)
# learning_rate multiplies the whole weight
c5 = AdaBoostClassifier(learning_rate=0.5, n_estimators=3, random_state=0).fit(X, y)
print('lr 0.5 weights', c5.estimator_weights_, 'from errors', 0.5 * np.log((1 - c5.estimator_errors_) / c5.estimator_errors_))
# feature importances weighted by estimator weights
fi = sum(w * est.feature_importances_ for w, est in zip(a, c.estimators_)) / a.sum()
print('feature_importances_ diff', np.abs(fi - c.feature_importances_).max())
# regressor: weighted median of given predictions (lower weighted median)
r = AdaBoostRegressor().fit(np.arange(6.)[:, None], np.arange(6.))
r.estimators_ = [DummyRegressor(strategy='constant', constant=v).fit([[0]], [v]) for v in [3.0, 1.0, 2.0]]
r.estimator_weights_ = np.array([0.9, 0.7, 0.6]); print('weighted median of (3,1,2) weights (.9,.7,.6):', r.predict([[0.]]))
r.estimator_weights_ = np.array([1.0, 0.5, 0.5]); print('weighted median of (3,1,2) weights (1,.5,.5):', r.predict([[0.]]))
# regressor fit ignores sample_weight in the base learner (bootstrap instead): check base learners fitted on resamples
Xd, yd = load_diabetes(return_X_y=True); rr = AdaBoostRegressor(n_estimators=3, random_state=0).fit(Xd, yd)
print('regressor estimator weights', rr.estimator_weights_, 'errors', rr.estimator_errors_)
print('beta check', np.abs(rr.estimator_weights_ - np.log((1 - rr.estimator_errors_) / rr.estimator_errors_)).max())
print('regressor loss options', AdaBoostRegressor._parameter_constraints['loss'][0].options)
print('staged_predict last == predict', np.array_equal(list(c.staged_predict(X))[-1], c.predict(X)))
print('staged_score exists', hasattr(c, 'staged_score'), hasattr(c, 'staged_predict_proba'), hasattr(rr, 'staged_predict'))
