"""Checks every number of Sections 4.1, 4.2 and 4.4 (thermometer data)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from sklearn.linear_model import ElasticNet, LinearRegression
X = np.array([[18, 18], [19, 19], [20, 20], [21, 22], [22, 21.]]); y = np.array([6, 9, 10, 11, 14.])
n = 5; xm = X.mean(0); ym = y.mean(); Xc = X - xm; yc = y - ym
G = Xc.T @ Xc / n; c = Xc.T @ yc / n
print('means', xm, ym); print('Xc', Xc.T); print('yc', yc); print('G', G); print('c', c, 'yty/n', yc @ yc / n)
corr = np.corrcoef(X.T)[0, 1]; print('corr', corr)
ols = LinearRegression().fit(X, y); print('OLS', ols.coef_, ols.intercept_)
def solve(l1, l2):
    if l1 == 0:
        w = np.linalg.solve(G + l2 * np.eye(2), c)
    else:
        a = l1 + l2; m = ElasticNet(alpha=a, l1_ratio=l1 / a, tol=1e-14, max_iter=100000).fit(X, y); w = m.coef_
    return w, ym - xm @ w
for nm, l1, l2 in [('lasso', 0.5, 0), ('ridge', 0, 0.5), ('enet', 0.5, 0.5)]:
    w, b = solve(l1, l2); print(nm, l1, l2, np.round(w, 4), round(b, 4), 'pred at 21', np.round(np.array([21, 21]) @ w + b, 3))
# Example 4.4-1: two sweeps by hand, alpha=1, l1_ratio=0.5
l1 = l2 = 0.5; w = np.zeros(2); S = lambda z, t: np.sign(z) * max(abs(z) - t, 0)
for sweep in range(1, 4):
    for j in range(2):
        k = 1 - j; z = c[j] - G[j, k] * w[k]; w[j] = S(z, l1) / (G[j, j] + l2)
        print(f'sweep {sweep} j={j+1} z={z:.6f} w={w[j]:.6f}')
A = G + l2 * np.eye(2); rhs = c - l1; wex = np.linalg.solve(A, rhs); print('exact', wex, 'det', np.linalg.det(A), 'b', ym - xm @ wex)
e = yc - Xc @ wex; print('resid', np.round(e, 4))
print('optimality', Xc.T @ e / n, l1 + l2 * wex)
print('grouping lhs', l2 * (wex[0] - wex[1]), 'rhs', (Xc[:, 0] - Xc[:, 1]) @ e / n)
print('bound', np.linalg.norm(Xc[:, 0] - Xc[:, 1]) * np.linalg.norm(yc) / (n * l2), 'with e', np.linalg.norm(Xc[:, 0] - Xc[:, 1]) * np.linalg.norm(e) / (n * l2))
# Example 4.4-2: alpha_max and duplicate column
for rho in (1, 0.5):
    print('rho', rho, 'alpha_max', np.abs(Xc.T @ yc).max() / (n * rho))
a = 7.0; l1, l2 = a * 0.5, a * 0.5; print('at 7.0: w1', S(c[0], l1) / (G[0, 0] + l2), 'z2 after', c[1] - G[1, 0] * S(c[0], l1) / (G[0, 0] + l2), 'l1', l1)
m = ElasticNet(alpha=7.0, l1_ratio=0.5, tol=1e-14).fit(X, y); print('sk 7.0', m.coef_)
print('grid eps=0.01 m=5', np.geomspace(7.2, 0.072, 5))
X2 = X.copy(); X2[:, 1] = X[:, 0]
for a, r in [(0.5, 1.0), (1.0, 0.5)]:
    m = ElasticNet(alpha=a, l1_ratio=r, tol=1e-14, max_iter=100000).fit(X2, y); print('dup', a, r, m.coef_, m.intercept_)
v = G[0, 0]; print('dup formula', (c[0] - 0.5) / (2 * v + 0.5), 'sum', 2 * (c[0] - 0.5) / (2 * v + 0.5), 'lasso total', (c[0] - 0.5) / v)
print('dup ridge-like split check: obj', )
