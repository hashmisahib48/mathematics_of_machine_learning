"""Checks of the numbers in Sections 7.1, 7.2 and 7.4 (tiny iris data)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from smx import softmax, loss_grad
from softmax_reg import SoftmaxRegression
x = np.array([[1.4], [1.4], [4.7], [4.5], [6.0], [5.1]]); y = np.array([0, 0, 1, 1, 2, 2]); Y = np.eye(3)[y]
n = 6
def hessian(W, b, X, lam_w):
    """Hessian of sum-form J in (W, b) stacked per class [w_k, b_k]; penalty on W only."""
    X1 = np.c_[X, np.ones(len(X))]; P = softmax(X @ W.T + b); K, q = len(b), X1.shape[1]
    H = np.zeros((K * q, K * q))
    for k in range(K):
        for l in range(K):
            s = P[:, k] * ((k == l) - P[:, l]); H[k*q:(k+1)*q, l*q:(l+1)*q] = (X1 * s[:, None]).T @ X1
    D = np.zeros(K * q)
    for k in range(K): D[k*q:k*q+q-1] = lam_w
    return H + np.diag(D)
print('sum x', x.sum(), 'class sums', [x[y == k].sum() for k in range(3)])
J0, gW, gb = loss_grad(np.zeros((3, 1)), np.zeros(3), x, Y, 1.0)
print('J0', J0, J0 / n, 'gW', gW.ravel(), 'gW/n', gW.ravel() / n, 'gb', gb)
m = SoftmaxRegression(tol=1e-12).fit(x, y); W, b = m.coef_, m.intercept_
print('W', W.ravel(), 'b', b)
P = m.predict_proba(x); print('P\n', P.round(4))
print('lam w_k', W.ravel(), ' sum (y-p)x', ((Y - P) * x).sum(0))
print('scores at 4.0', (4.0 * W.ravel() + b).round(4), 'P', m.predict_proba([[4.0]]).round(4))
J, gW, gb = loss_grad(W, b, x, Y, 1.0); print('J at min', J, J / n, 'grad', gW.ravel(), gb)
for lam in (0.0, 1.0):
    ev = np.linalg.eigvalsh(hessian(W, b, x, lam)); print('lam', lam, 'eig of H/n', (ev / n).round(4))
# one step of gd from zero, eta 0.2
w1 = -0.2 * (np.array([4.9, -1.5, -3.4]) / 6); print('w after step', w1.round(4))
T = x * w1; Pp = softmax(T); print('P after one step\n', Pp.round(4))
# K = 2 equivalence on the tiny data (classes 1, 2)
# shift invariance demo
print('shift: P(4.0) with rows +5', softmax(np.array([[4.0]]) @ (W + 5).T + b).round(4))
# overflow demo
print('np.exp(710)', np.exp(np.float64(709.0)))
