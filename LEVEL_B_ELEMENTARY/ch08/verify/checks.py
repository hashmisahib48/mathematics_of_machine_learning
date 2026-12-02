"""Facts about scikit-learn 1.9.1 quoted in Sections 8.2 and 8.6, and the numbers on the slates."""
import inspect, numpy as np, sklearn
import sklearn.naive_bayes as S
from sklearn.preprocessing import binarize
from sklearn.datasets import load_digits
print('sklearn', sklearn.__version__)
for c in [S.MultinomialNB, S.BernoulliNB, S.ComplementNB, S.CategoricalNB]: print(c.__name__, inspect.signature(c), 'partial_fit:', hasattr(c, 'partial_fit'))
print('binarize(0,7,8; t=7) =', binarize(np.array([[0, 7, 8]]), threshold=7))
m = S.CategoricalNB().fit([[0], [1], [1]], [0, 1, 1])
try: m.predict([[2]])
except Exception as e: print('unseen category:', type(e).__name__)
print('with min_categories=3:', S.CategoricalNB(min_categories=3).fit([[0], [1], [1]], [0, 1, 1]).predict_proba([[2]]).round(4))
# array alpha
X, y = load_digits(return_X_y=True); a = np.full(64, 0.5); a[:8] = 2.0
mm = S.MultinomialNB(alpha=a).fit(X, y); N = mm.feature_count_
print('array alpha matches (N+a)/(N_c+sum a):', np.allclose(np.exp(mm.feature_log_prob_), (N + a) / (N.sum(1, keepdims=True) + a.sum())))
# two classes: complement = multinomial with equal priors
k = (y == 3) | (y == 8)
c = S.ComplementNB().fit(X[k], y[k]); u = S.MultinomialNB(fit_prior=False).fit(X[k], y[k])
dc = np.diff(c.predict_joint_log_proba(X[k]), axis=1); du = np.diff(u.predict_joint_log_proba(X[k]), axis=1)
print('two classes, complement score difference = multinomial (equal priors):', np.allclose(dc, du), ' same labels:', (c.predict(X[k]) == u.predict(X[k])).all())
# ComplementNB ignores class_prior
c2 = S.ComplementNB(class_prior=[0.9, 0.1]).fit(X[k], y[k]); print('ComplementNB class_prior ignored:', np.allclose(c2.predict_proba(X[k]), c.predict_proba(X[k])))
# slates
p = [1 / 3 * 2 / 7 * 16 / 49 * 1 / 7, 1 / 2 * 0.6 * 0.04 * 0.2, 1 / 6 * 0.2 * 0.04 * 0.6]
print('products', np.round(p, 6), 'sum', round(sum(p), 6), 'P(politics)', round(p[0] / sum(p), 4))
print('smallest subnormal', np.finfo(float).smallest_subnormal, 'ln', round(np.log(np.finfo(float).smallest_subnormal), 2), 'exp(-745)', np.exp(-745.), 'exp(-746)', np.exp(-746.))
