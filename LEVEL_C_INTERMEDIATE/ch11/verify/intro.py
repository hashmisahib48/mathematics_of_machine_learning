"""Section 11.1 example and Example 11.4-1: one tree against 100 bagged trees on 20 points."""
import numpy as np
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
f = lambda x: np.sin(x)
def data(rs, n=20):
    x = np.sort(rs.uniform(0, 6, n)); return x, f(x) + rs.normal(0, 0.4, n)
rs = np.random.RandomState(1); x, y = data(rs)
print('x', np.round(x, 2)); print('y', np.round(y, 2))
g = np.linspace(0, 6, 601)
t = DecisionTreeRegressor(random_state=0).fit(x[:, None], y)
b = BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=0).fit(x[:, None], y)
mse = lambda p: np.mean((p - f(g)) ** 2)
print('one data set: error vs sin over [0,6]: tree %.4f  bagged %.4f' % (mse(t.predict(g[:, None])), mse(b.predict(g[:, None]))))
print('tree leaves', t.get_n_leaves(), 'distinct bagged values', len(np.unique(np.round(b.predict(g[:, None]), 10))))
# repeated training sets: per-tree predictions at x0
x0 = np.array([[1.5], [3.0], [4.5]]); R, B = 400, 100
Ptree = np.zeros((R, B, 3)); Psingle = np.zeros((R, 3)); err_t = []; err_b = []
rs = np.random.RandomState(2)
for r in range(R):
    xx, yy = data(rs)
    m = BaggingRegressor(DecisionTreeRegressor(), n_estimators=B, random_state=r).fit(xx[:, None], yy)
    Ptree[r] = np.array([e.predict(x0) for e in m.estimators_])
    s = DecisionTreeRegressor(random_state=r).fit(xx[:, None], yy); Psingle[r] = s.predict(x0)
    err_t.append(mse(s.predict(g[:, None]))); err_b.append(mse(m.predict(g[:, None])))
for k in range(3):
    P = Ptree[:, :, k]
    s2 = P.var(); rho_s2 = np.mean([np.cov(P[:, i], P[:, j])[0, 1] for i, j in zip(range(0, B, 2), range(1, B, 2))])
    rho = rho_s2 / s2
    print('x0=%.1f  sigma2 %.4f  rho %.3f  var single tree %.4f  var avg10 emp %.4f pred %.4f  var avg100 emp %.4f pred %.4f  limit %.4f' % (
        x0[k, 0], s2, rho, Psingle[:, k].var(), P[:, :10].mean(1).var(), rho * s2 + (1 - rho) * s2 / 10, P.mean(1).var(), rho * s2 + (1 - rho) * s2 / 100, rho * s2))
    print('   bias^2 single %.4f  bagged %.4f' % ((Psingle[:, k].mean() - f(x0[k, 0])) ** 2, (P.mean() - f(x0[k, 0])) ** 2))
print('mean integrated error over %d sets: tree %.4f bagged %.4f  noise var 0.16' % (R, np.mean(err_t), np.mean(err_b)))
