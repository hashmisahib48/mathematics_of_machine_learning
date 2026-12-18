"""Checks of Examples 11.4-1 to 11.4-3."""
import numpy as np
from math import exp
from fractions import Fraction as Fr
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
print('--- 11.4-1')
n = 20; q = (1 - 1 / n) ** n
print('P(oob) n=20 %.4f e^-1 %.4f expected oob %.3f in-bag distinct %.3f never-oob B=10 %.4f' % (q, exp(-1), n * q, n * (1 - q), (1 - q) ** 10))
s2, rho = 0.1610, 0.508
for B in [1, 10, 100]: print('B=%3d var %.5f' % (B, rho * s2 + (1 - rho) * s2 / B))
print('limit %.5f; ratio B=10 to single %.3f' % (rho * s2, (rho * s2 + (1 - rho) * s2 / 10) / s2))
print('--- 11.4-2')
X = np.arange(1, 7.)[:, None]; y = np.array([5, 6, 7, 15, 16, 18.])
m = BaggingRegressor(DecisionTreeRegressor(max_depth=1), n_estimators=3, oob_score=True, random_state=24).fit(X, y)
for b, (e, s) in enumerate(zip(m.estimators_, m.estimators_samples_)):
    c = np.bincount(s, minlength=6); print('tree', b + 1, 'counts', c, 'x in bag', sorted(s + 1), 'threshold', e.tree_.threshold[0], 'leaves', np.round(e.tree_.value.ravel()[1:], 4))
    # every candidate threshold, weighted SSE
    xs = np.unique(s + 1)
    for a, bb in zip(xs, xs[1:]):
        t = (a + bb) / 2; L = [y[i] for i in s if i + 1 <= t]; R = [y[i] for i in s if i + 1 > t]
        print('    s=%.1f SSE %.3f' % (t, np.sum((np.array(L) - np.mean(L)) ** 2) + np.sum((np.array(R) - np.mean(R)) ** 2)))
print('oob prediction', np.round(m.oob_prediction_, 4), 'residuals', np.round(y - m.oob_prediction_, 4))
mse = np.mean((y - m.oob_prediction_) ** 2); print('oob MSE %.4f  var y %.4f  oob R2 %.4f sklearn %.4f' % (mse, y.var(), 1 - mse / y.var(), m.oob_score_))
print('bagged predictions at 2, 3.5 and training', m.predict([[2], [3.5]]), np.round(m.predict(X), 4), 'train R2 %.4f' % r2_score(y, m.predict(X)))
print('fractions', Fr(46, 3), Fr(20, 3), Fr(23, 4), [float(v) for v in [(Fr(46, 3) + 16) / 2]])
print('--- 11.4-3  Level A points A-H')
P = np.array([[1, 4], [2, 7], [3, 2], [5, 6], [6, 2], [6, 8], [7, 5], [8, 4]]); c = np.array([0, 0, 0, 1, 0, 1, 1, 0])
g = lambda z: 1 - np.sum((np.bincount(z, minlength=2) / len(z)) ** 2) if len(z) else 0
def split(j, s):
    L = c[P[:, j] <= s]; R = c[P[:, j] > s]; return (len(L) * g(L) + len(R) * g(R)) / len(c), ''.join('ABCDEFGH'[i] for i in np.flatnonzero(P[:, j] <= s))
print('root gini', g(c))
u1, u2 = 0.62, 0.35; s1 = 1 + 7 * u1; s2_ = 2 + 6 * u2
print('thresholds', s1, s2_, 'x1 split', split(0, s1), 'x2 split', split(1, s2_))
print('best x1 alone (RF with m=1 drawing x1):', min((split(0, s)[0], s) for s in [1.5, 2.5, 4, 5.5, 6.5, 7.5]))
print('CART best x2<=4.5', split(1, 4.5))
print('decrease extra', g(c) - split(1, s2_)[0], ' P(x2 threshold in [4,5), same partition) =', (5 - 4) / 6)
for s in np.linspace(2.01, 7.99, 7): print('  x2<=%.2f' % s, split(1, s))
