"""Facts about sklearn.svm 1.9.1 used in the text."""
import warnings, numpy as np
from sklearn import svm
from sklearn.datasets import load_breast_cancer, load_iris, load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel, sigmoid_kernel
bc = load_breast_cancer(); X = StandardScaler().fit_transform(bc.data); y = bc.target
s = svm.SVC().fit(X, y)
print('gamma scale', s._gamma, 1 / (X.shape[1] * X.var()))
Xr = bc.data[:, :5]; s2 = svm.SVC().fit(Xr, y); print('raw gamma', s2._gamma, 1/(5*Xr.var()))
# decision function rebuilt
for k, K in [('rbf', lambda A, B, g: rbf_kernel(A, B, gamma=g)), ('poly', lambda A, B, g: (g * A @ B.T + 1.5) ** 3),
             ('sigmoid', lambda A, B, g: np.tanh(g * A @ B.T + 0.5))]:
    m = svm.SVC(kernel=k, coef0=1.5 if k == 'poly' else 0.5, gamma=0.02).fit(X, y)
    f = K(X, m.support_vectors_, 0.02) @ m.dual_coef_[0] + m.intercept_[0]
    print(k, 'max diff', abs(f - m.decision_function(X)).max(), 'classes', m.classes_, 'sign ok', np.all((f > 0) == (m.predict(X) == 1)))
# sign of dual_coef_: positive for classes_[1]
print('dual_coef sign vs y', np.all(np.sign(s.dual_coef_[0]) == np.where(y[s.support_] == 1, 1, -1)))
print('support order classes', y[s.support_][:3], y[s.support_][-3:], s.n_support_)
# XOR
Xx = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float); yx = np.array([1, 1, -1, -1])
m = svm.SVC(kernel='poly', degree=2, gamma=1, coef0=1, C=1, tol=1e-10).fit(Xx, yx)
print('xor', m.support_, m.dual_coef_, m.intercept_, m.decision_function([[2, 3], [0.5, -2]]))
try: svm.SVC(kernel='linear').fit(Xx, yx); print('linear xor', svm.SVC(kernel='linear').fit(Xx, yx).predict(Xx))
except Exception as e: print(e)
# NuSVC
for nu in [0.05, 0.2, 0.5]:
    m = svm.NuSVC(nu=nu, tol=1e-8).fit(X, y)
    f = m.decision_function(X); marg = np.where(y == 1, 1, -1) * f
    C_eq = abs(m.dual_coef_).max()
    s3 = svm.SVC(C=C_eq, tol=1e-8).fit(X, y)
    print('nu', nu, 'SV frac', len(m.support_) / len(y), 'margin err frac', np.mean(marg < 1 - 1e-6), 'bounded frac', np.mean(abs(m.dual_coef_) > C_eq * (1 - 1e-6)),
          'C_eq %.4f' % C_eq, 'SVC same', np.array_equal(np.sort(s3.support_), np.sort(m.support_)), abs(s3.decision_function(X) - f).max())
try: svm.NuSVC(nu=0.9).fit(X, y)
except Exception as e: print('nu 0.9:', e, 2 * min(np.bincount(y)) / len(y))
print('defaults', svm.SVC().get_params())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); m = svm.SVC(probability=True, random_state=0).fit(X, y); print([str(x.message)[:200] for x in w])
    P = m.predict_proba(X); print('disagree', np.sum((P[:, 1] > 0.5) != (m.predict(X) == 1)), 'probA', m.probA_, m.probB_)
# SVR sign
d = load_diabetes(); Xd, yd = d.data, d.target
r = svm.SVR(C=100, epsilon=10).fit(Xd, yd); res = yd[r.support_] - r.predict(Xd[r.support_])
print('svr sign', np.all(np.sign(r.dual_coef_[0]) == np.sign(res)), r.intercept_, len(r.support_))
