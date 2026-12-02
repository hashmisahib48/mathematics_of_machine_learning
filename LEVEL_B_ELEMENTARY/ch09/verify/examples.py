"""All intermediate numbers of Examples 9.4-1 and 9.4-2."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from sklearn.datasets import load_iris
from lda import LDA
from discr import QDA
X, y = load_iris(return_X_y=True); rows = [50, 51, 52, 53, 100, 101, 102, 103]
x, t = X[rows, 2:4], y[rows] - 1; z = np.array([[4.8, 1.8]])
l = LDA().fit(x, t); S = l.covariance_; d = l.means_[1] - l.means_[0]
print('means', l.means_); print('class covs', [np.cov(x[t == k].T, bias=True).round(6) for k in (0, 1)])
print('pooled', S.round(6), 'det', np.linalg.det(S), 'inv', np.linalg.inv(S).round(3))
w = np.linalg.solve(S, d); m = l.means_.mean(0); print('w', w.round(4), 'x-mid', z[0] - m, 'logodds', w @ (z[0] - m))
print('P', l.predict_proba(z), 'D2', d @ w, 'lambda', 0.25 * d @ w, 'ratio', l.explained_variance_ratio_)
q = QDA().fit(x, t)
for k in (0, 1):
    C = q.covariance_[k]; e = z[0] - q.means_[k]
    print(k, 'det', np.linalg.det(C), '-0.5 ln det', -0.5 * np.log(np.linalg.det(C)), 'D2', e @ np.linalg.solve(C, e),
          'numerator', C[1, 1] * e[0]**2 - 2 * C[0, 1] * e[0] * e[1] + C[0, 0] * e[1]**2)
print('delta', q.decision_function(z), 'P', q.predict_proba(z))
