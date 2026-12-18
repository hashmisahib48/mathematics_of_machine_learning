"""Checks of Examples 9.4-1 to 9.4-3 and of the numbers in Sections 9.1-9.2."""
import sys, os, numpy as np
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from smo import kernel, smo
from sklearn import svm
X = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float); y = np.array([1, 1, -1, -1.])
K = kernel(X, X, 'poly', 1.0, 1.0, 2); print('K\n', K)
phi = lambda x: np.array([1, np.sqrt(2) * x[0], np.sqrt(2) * x[1], x[0]**2, np.sqrt(2) * x[0] * x[1], x[1]**2])
F = np.array([phi(x) for x in X]); print('phi check', abs(F @ F.T - K).max())
Q = np.outer(y, y) * K; print('Q\n', Q, 'row sums', Q.sum(1))
a = np.full(4, 1 / 8); w = (a * y) @ F; print('w', w, '|w|^2', w @ w, 'sum a', a.sum(), 'width', 2 / np.sqrt(w @ w))
print('f(2,3)', w @ phi([2, 3]), 'f(0.5,-2)', w @ phi([0.5, -2]))
m = svm.SVC(kernel='poly', degree=2, gamma=1, coef0=1, C=1, tol=1e-12).fit(X, y)
print('sk', m.support_, m.dual_coef_, m.intercept_)
for C in [0.1, 0.125, 0.2]:
    m = svm.SVC(kernel='poly', degree=2, gamma=1, coef0=1, C=C, tol=1e-12).fit(X, y); print('C', C, m.dual_coef_, m.intercept_, m.predict(X))
# rbf on XOR
for g in [0.5, 1]:
    m = svm.SVC(kernel='rbf', gamma=g, C=10, tol=1e-12).fit(X, y); print('rbf', g, m.dual_coef_, m.intercept_, m.decision_function(X))
# ---- SMO trace, Example 9.4-2
a = np.zeros(4); G = -np.ones(4); Kd = np.diag(K); C = 1.0
for step in range(5):
    v = -y * G
    up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0)); low = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))
    i = np.flatnonzero(up)[np.argmax(v[up])]; mm, MM = v[i], v[low].min()
    print(f'step {step+1}: G={G}, v={v}, up={np.flatnonzero(up)+1}, low={np.flatnonzero(low)+1}, i={i+1}, m={mm}, M={MM}')
    if mm - MM < 1e-12: print('stop'); break
    b = v[i] - v; q = Kd[i] + Kd - 2 * K[i]; ok = np.flatnonzero(low & (b > 0)); sc = b[ok]**2 / q[ok]
    j = ok[np.argmax(sc)]; print('  b', b, 'q', q, 'cand', ok + 1, 'b2/q', sc, 'j', j + 1)
    t = min(b[j] / q[j], C - a[i] if y[i] > 0 else a[i], a[j] if y[j] > 0 else C - a[j])
    a[i] += y[i] * t; a[j] -= y[j] * t; G += t * y * (K[:, i] - K[:, j]); print('  t', t, 'a', a, 'G', G)
print('decrease step1', 2**2 / (2 * 16))
obj = lambda a: 0.5 * a @ Q @ a - a.sum(); print('obj', obj(np.array([1/8, 0, 1/8, 0])), obj(np.full(4, 1/8)))
# ---- SVR, Example 9.4-3
x = np.arange(4.)[:, None]; t = np.array([0, 2, 1, 3.])
for eps, C in [(1, 1), (0.5, 1)]:
    r = svm.SVR(kernel='linear', C=C, epsilon=eps, tol=1e-12).fit(x, t)
    f = r.predict(x); print('SVR eps', eps, 'w', r.coef_, 'b', r.intercept_, 'sv', r.support_, 'beta', r.dual_coef_, 'resid', t - f,
                            'slack', np.maximum(0, abs(t - f) - eps))
    w = r.coef_[0, 0]; P = 0.5 * w * w + C * np.maximum(0, abs(t - f) - eps).sum(); print('  primal', P)
    beta = np.zeros(4); beta[r.support_] = r.dual_coef_[0]
    D = -0.5 * beta @ (x @ x.T) @ beta - eps * abs(beta).sum() + t @ beta; print('  dual', D)
print(Fr(5, 9), 0.5 * (2/3)**2 + 2/3, Fr(1,2)*Fr(4,9)+Fr(2,3))
# own SVR check
sys.path.insert(0, '../code'); from svr import SVR
o = SVR(kernel='linear', C=1, epsilon=0.5, tol=1e-12).fit(x, t); print('own svr', o.support_, o.dual_coef_, o.intercept_)
