import numpy as np
from sklearn import svm
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from ksvm import SVC
from svr import SVR

Xx = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float)
kw = dict(kernel="poly", degree=2, gamma=1.0, coef0=1.0)
own = SVC(**kw).fit(Xx, [1, 1, -1, -1])
print("XOR", own.support_, own.dual_coef_, own.intercept_)

bc, d = load_breast_cancer(), load_diabetes()
Xb = StandardScaler().fit_transform(bc.data)
for name, X, y, own, sk in [
        ("tumors", Xb, bc.target, SVC(tol=1e-6), svm.SVC(tol=1e-6)),
        ("diabetes", d.data, d.target, SVR(C=100.0, epsilon=10.0,
         tol=1e-6), svm.SVR(C=100.0, epsilon=10.0, tol=1e-6))]:
    own.fit(X, y)
    sk.fit(X, y)
    f = getattr(sk, "decision_function", sk.predict)
    print(name, "SVs", len(own.support_), "same support_:",
          np.array_equal(own.support_, sk.support_))
    print("  max |d dual_coef_| %.1e  |d f(x)| %.1e" % (
        abs(own.dual_coef_ - sk.dual_coef_).max(),
        abs(own.decision_function(X) - f(X)).max()))
