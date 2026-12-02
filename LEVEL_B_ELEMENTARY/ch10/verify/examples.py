"""Hand numbers of Sections 10.1 and 10.4, checked against scikit-learn."""
import numpy as np
from sklearn.neighbors import (NearestCentroid, RadiusNeighborsClassifier,
                               RadiusNeighborsRegressor)
X = np.array([[1, 3], [2, 5], [4, 4], [5, 2], [7, 3], [8, 5]], float)
y = np.array([0, 0, 1, 1, 2, 2]); t = np.array([12, 15, 20, 18, 25, 29.])
z = np.array([3., 3.])
n, K = 6, 3
C = np.array([X[y == k].mean(0) for k in range(K)]); xb = X.mean(0)
print('centroids', C, 'overall', xb.round(4))
print('dist to centroids', np.linalg.norm(C - z, axis=1).round(4), 'sq', ((C - z)**2).sum(1))
# linear scores
g = C @ z - 0.5 * (C**2).sum(1); print('scores g', g)
s = np.sqrt(((X - C[y])**2).sum(0) / (n - K)); s0 = np.median(s)
nk = np.bincount(y); m = np.sqrt(1 / nk - 1 / n)
print('SS', ((X - C[y])**2).sum(0), 's', s.round(4), 's0', s0.round(4), 'm', m.round(4))
print('s+s0', (s + s0).round(4), 'm(s+s0)', (m[:, None] * (s + s0)).round(4))
d = (C - xb) / (m[:, None] * (s + s0)); print('d\n', d.round(4))
for D in (0.5, 3.0):
    dp = np.sign(d) * np.maximum(np.abs(d) - D, 0)
    Cs = xb + m[:, None] * (s + s0) * dp
    print('Delta', D, 'dprime\n', dp.round(4), '\nshrunk\n', Cs.round(4))
    dist = np.linalg.norm(Cs - z, axis=1); print(' dist', dist.round(4), (dist**2).round(4))
    sk = NearestCentroid(shrink_threshold=D).fit(X, y)
    print(' sk', np.allclose(sk.centroids_, Cs), sk.predict([z]))
sk = NearestCentroid().fit(X, y); print('plain sk', sk.predict([z]), np.allclose(sk.deviations_, d))
print('within std', sk.within_class_std_dev_)
print('proba', sk.predict_proba([z]).round(4), sk.decision_function([z]).round(4))
md = NearestCentroid(metric='manhattan').fit(X, y); print('manhattan', md.centroids_)
# radius
dz = np.linalg.norm(X - z, axis=1); print('dist z', dz.round(4))
for r in (1.0, 2.0, 2.5):
    for w in ('uniform', 'distance'):
        c = RadiusNeighborsClassifier(radius=r, weights=w, outlier_label=-1).fit(X, y)
        rg = RadiusNeighborsRegressor(radius=r, weights=w).fit(X, t)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            print(r, w, c.predict_proba([z]).round(4), c.predict([z]), rg.predict([z]).round(4))
v = 1 / dz[dz <= 2.5]; print('weights', v.round(4), v.sum().round(4), (v * t[dz <= 2.5]).sum().round(4))
