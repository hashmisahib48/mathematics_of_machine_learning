"""SMO steps of the own solver against n_iter_ of libsvm (text of Section 9.5)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from sklearn import svm
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from ksvm import SVC
from svr import SVR
bc, d = load_breast_cancer(), load_diabetes(); Xb = StandardScaler().fit_transform(bc.data)
for tol in [1e-3, 1e-6]:
    o = SVC(tol=tol).fit(Xb, bc.target); s = svm.SVC(tol=tol).fit(Xb, bc.target); print('tumors', tol, o.n_iter_, s.n_iter_)
    o = SVR(C=100., epsilon=10., tol=tol).fit(d.data, d.target); s = svm.SVR(C=100., epsilon=10., tol=tol).fit(d.data, d.target); print('diabetes', tol, o.n_iter_, s.n_iter_)
