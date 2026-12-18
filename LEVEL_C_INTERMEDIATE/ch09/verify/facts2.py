"""More checks: NuSVR vs SVR, CalibratedClassifierCV sigmoid, OvO layout."""
import numpy as np
from sklearn import svm
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from scipy.special import expit
d = load_diabetes(); Z = StandardScaler().fit_transform(d.data); y = d.target
for nu in [0.2, 0.5]:
    r = svm.NuSVR(nu=nu, C=100, tol=1e-8).fit(Z, y); res = y - r.predict(Z); b = np.zeros(len(y)); b[r.support_] = r.dual_coef_[0]
    free = (abs(b) > 1e-8) & (abs(b) < 100 * (1 - 1e-8)); eps = abs(res[free]).mean()
    print('nu', nu, 'eps from free %.4f sd %.2e' % (eps, abs(res[free]).std()), 'outside', np.mean(abs(res) > eps + 1e-6), 'SV frac', len(r.support_) / len(y), 'sum|b|/(Cn)', abs(b).sum() / (100 * len(y)))
    s = svm.SVR(C=100, epsilon=eps, tol=1e-8).fit(Z, y); print('  SVR same', np.array_equal(s.support_, r.support_), abs(s.predict(Z) - r.predict(Z)).max())
bc = load_breast_cancer(); Zb = StandardScaler().fit_transform(bc.data)
c = CalibratedClassifierCV(svm.SVC(), ensemble=False).fit(Zb, bc.target); cal = c.calibrated_classifiers_[0].calibrators[0]
f = c.calibrated_classifiers_[0].estimator.decision_function(Zb)
print('CCV exact', abs(c.predict_proba(Zb)[:, 1] - expit(-(cal.a_ * f + cal.b_))).max(), 'same f as SVC', abs(f - svm.SVC().fit(Zb, bc.target).decision_function(Zb)).max())
ir = load_iris(); m = svm.SVC().fit(ir.data, ir.target)
print('iris n_support', m.n_support_, 'dual_coef shape', m.dual_coef_.shape, 'intercept', m.intercept_.shape, 'ovo df', svm.SVC(decision_function_shape='ovo').fit(ir.data, ir.target).decision_function(ir.data[:1]))
# rebuild OvO for pair (0,1): coefficients: rows k-1 for class pairs
sv = m.support_vectors_; ns = np.r_[0, np.cumsum(m.n_support_)]; from sklearn.metrics.pairwise import rbf_kernel
Kx = rbf_kernel(ir.data[:3], sv, gamma=m._gamma)
def pair(i, j, k):
    ci, cj = slice(ns[i], ns[i+1]), slice(ns[j], ns[j+1])
    return Kx[:, ci] @ m.dual_coef_[j-1, ci] + Kx[:, cj] @ m.dual_coef_[i, cj] + m.intercept_[k]
print([pair(0,1,0), pair(0,2,1), pair(1,2,2)])
print(svm.SVC(decision_function_shape='ovo').fit(ir.data, ir.target).decision_function(ir.data[:3]))
