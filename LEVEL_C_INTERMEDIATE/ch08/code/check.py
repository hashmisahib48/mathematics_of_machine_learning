import numpy as np
from sklearn import svm
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from svmqp import SVC
from dcd import LinearSVC

X8 = np.array([[0, 0], [1, 0], [1, 1], [3, 1], [1, 3], [3, 3],
               [0, 1.5], [0.5, 0.5]])
y8 = np.array([-1, -1, -1, 1, 1, 1, -1, 1])
iris = load_iris()
keep = iris.target > 0                          # versicolor, virginica
Xi, yi = iris.data[keep, 2:], iris.target[keep]
for name, X, y in [("8 points", X8, y8), ("iris", Xi, yi)]:
    own = SVC(C=1.0).fit(X, y)
    sk = svm.SVC(kernel="linear", C=1.0, tol=1e-8).fit(X, y)
    print(name, "w", own.coef_.round(4), "b", own.intercept_.round(4))
    print("  same support_:", np.array_equal(own.support_, sk.support_),
          own.n_support_, sk.n_support_)
    print("  max |dw|, |db|: %.1e %.1e" % (
        abs(own.coef_ - sk.coef_).max(),
        abs(own.intercept_ - sk.intercept_).max()))

bc = load_breast_cancer()
Xb = StandardScaler().fit_transform(bc.data)
for s in [1.0, 10.0]:
    own = LinearSVC(C=1.0, intercept_scaling=s, tol=1e-8,
                    max_iter=20000).fit(Xb, bc.target)
    sk = svm.LinearSVC(loss="hinge", C=1.0, intercept_scaling=s,
                       tol=1e-8, max_iter=100000).fit(Xb, bc.target)
    print("cancer s=%g epochs %d b %.4f" % (s, own.n_iter_,
                                           own.intercept_[0]),
          "max |dw| %.1e" % abs(own.coef_ - sk.coef_).max())
