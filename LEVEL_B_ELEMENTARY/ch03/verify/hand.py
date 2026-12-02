"""Every number of Sections 3.1, 3.2 and 3.4 (hand calculations), checked with NumPy and scikit-learn."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import numpy as np
from lasso import Lasso
from cd_tools import soft_threshold, duality_gap
from sklearn.linear_model import Lasso as SkLasso, LinearRegression
np.set_printoptions(suppress=True)
x1 = np.array([2, 4, 5, 7, 9.]); x2 = np.array([1, 2, 1, 3, 2.]); x3 = np.array([20, 24, 22, 19, 23.])
y = np.array([14, 23, 24, 35, 38.]); n = 5
print('== Section 3.1: three features (distance, stops, temperature)')
X3 = np.c_[x1, x2, x3]
L = LinearRegression().fit(X3, y); print('LS coef', L.coef_.round(4), 'b', round(L.intercept_, 4), 'R2', round(L.score(X3, y), 4))
for a in [0.5, 2.0]:
    m = SkLasso(alpha=a).fit(X3, y); o = Lasso(a).fit(X3, y)
    print('alpha', a, 'sk', m.coef_.round(4), round(m.intercept_, 4), 'ours', o.coef_.round(4), 'R2', round(m.score(X3, y), 4))
    print('   pred 6km 2 stops 21C', m.predict([[6, 2, 21]]).round(3))
print('LS pred', L.predict([[6, 2, 21]]).round(3))
for a in [0.5, 2.0]:
    m = SkLasso(alpha=a, tol=1e-14, max_iter=10**6).fit(X3, y)
    print('converged alpha', a, m.coef_.round(4), round(m.intercept_, 4), 'R2', round(m.score(X3, y), 4), 'gap', m.dual_gap_)
print('== Example 3.4-1: one feature (distance)')
xc = x1 - x1.mean(); yc = y - y.mean(); print('means', x1.mean(), y.mean(), 'xc', xc, 'yc', yc)
s = xc @ xc / n; c = xc @ yc / n; print('Sxx', xc @ xc, 'Sxy', xc @ yc, 's', s, 'c', c, 'LS w', round(c / s, 4), 'LS b', round(y.mean() - x1.mean() * c / s, 4))
for a in [2, 25]:
    w = soft_threshold(c, a) / s; b = y.mean() - x1.mean() * w
    m = SkLasso(alpha=a).fit(x1[:, None], y); print('alpha', a, 'w', round(w, 4), 'b', round(b, 4), 'sk', m.coef_.round(4), round(m.intercept_, 4))
print('alpha_max one feature', abs(c))
print('== Example 3.4-2: two features, alpha = 2')
X = np.c_[x1, x2]; Xc = X - X.mean(0); s = (Xc ** 2).sum(0) / n; q = Xc.T @ yc / n
print('x2c', Xc[:, 1], 's', s, 'c', q, 'G12', Xc[:, 0] @ Xc[:, 1] / n, 'alpha_max', np.abs(q).max(), 'syy', yc @ yc / n, 'limit tol*syy', 1e-4 * yc @ yc / n)
def sweeps(a, K, show=True):
    w = np.zeros(2); r = yc.copy(); rows = []
    for k in range(1, K + 1):
        old = w.copy(); rh = []
        for j in range(2):
            rho = Xc[:, j] @ r / n + s[j] * w[j]; new = soft_threshold(rho, a) / s[j]; r -= (new - w[j]) * Xc[:, j]; w[j] = new; rh.append(rho)
        d = np.abs(w - old).max(); G = duality_gap(Xc, yc, w, r, a); J = 0.5 * (r @ r) / n + a * np.abs(w).sum()
        rows.append((k, rh[0], rh[1], w[0], w[1], d, d / np.abs(w).max(), G, J))
        if show: print(f'k={k} rho1={rh[0]:.4f} rho2={rh[1]:.4f} w=({w[0]:.4f}, {w[1]:.4f}) dmax={d:.5f} rel={d/np.abs(w).max():.2e} G={G:.6f} J={J:.6f}')
    return w, r
w, r = sweeps(2, 2)
print('r after sweep', r.round(4), 'sum r2', round(r @ r, 4), 'xc1.r/n', round(Xc[:, 0] @ r / n, 4), 'xc2.r/n', round(Xc[:, 1] @ r / n, 4))
J = 0.5 * (r @ r) / n + 2 * abs(w).sum(); D = (yc @ r - 0.5 * r @ r) / n; print('J', round(J, 4), 'D', round(D, 4), 'yc.r', round(yc @ r, 4), 'G', J - D)
print('b', round(y.mean() - X.mean(0) @ w, 4))
print('== Example 3.4-3: alpha = 1')
w, r = sweeps(1, 10)
print('fixed point', np.linalg.solve(np.array([[s[0], Xc[:, 0] @ Xc[:, 1] / n], [Xc[:, 0] @ Xc[:, 1] / n, s[1]]]), q - 1).round(4))
rr = (Xc[:, 0] @ Xc[:, 1]) ** 2 / ((Xc[:, 0] @ Xc[:, 0]) * (Xc[:, 1] @ Xc[:, 1])); print('r12^2', round(rr, 4), 'r12', round(np.sqrt(rr), 4))
m = SkLasso(alpha=1).fit(X, y); print('sk alpha1', m.coef_, m.intercept_, m.n_iter_, m.dual_gap_)
o = Lasso(1).fit(X, y); print('ours', o.coef_, o.intercept_, o.n_iter_, o.dual_gap_, 'pred 6,2', o.predict([[6, 2]]))
print('b', round(y.mean() - X.mean(0) @ o.coef_, 4), ' with rounded weights', round(26.8 - 5.4 * 3.3080 - 1.8 * 0.3345, 4))
print('== Figure 3.1-1: where the weights become zero (bisection on alpha)')
def zero_from(j, lo, hi):
    for _ in range(40):
        mid = (lo + hi) / 2
        if Lasso(mid, tol=1e-12, max_iter=10**6).fit(X3, y).coef_[j] == 0: hi = mid
        else: lo = mid
    return round(hi, 4)
print('temperature zero from', zero_from(2, 0.1, 0.5), ' stops zero from', zero_from(1, 0.5, 2.0))
