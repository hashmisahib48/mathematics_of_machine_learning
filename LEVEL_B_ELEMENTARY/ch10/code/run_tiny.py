"""Examples 10.4-1 and 10.4-2 with our classes and scikit-learn."""
import numpy as np
import sklearn.neighbors as sk
from centroid import NearestCentroid
from rnc import RadiusNeighborsClassifier
from rnr import RadiusNeighborsRegressor

X = np.array([[1, 3], [2, 5], [4, 4], [5, 2], [7, 3], [8, 5]])
y = np.array([0, 0, 1, 1, 2, 2]); t = np.array([12, 15, 20, 18, 25, 29])
z = np.array([[3, 3]])
for th in (None, 0.5):
    nc = NearestCentroid(shrink_threshold=th).fit(X, y)
    ref = sk.NearestCentroid(shrink_threshold=th).fit(X, y)
    print(f"threshold {th}: class {nc.predict(z)[0]}, same as sklearn",
          np.allclose(nc.centroids_, ref.centroids_))
    print("  d_kj", (np.round(nc.deviations_, 3) + 0.0).tolist())
for r, w in [(1.0, "uniform"), (2.0, "uniform"), (2.0, "distance")]:
    c = RadiusNeighborsClassifier(r, w, outlier_label=1).fit(X, y)
    g = RadiusNeighborsRegressor(r, w).fit(X, t)
    s = sk.RadiusNeighborsClassifier(radius=r, weights=w,
                                     outlier_label=1).fit(X, y)
    p = c.predict_proba(z); ok = np.allclose(p, s.predict_proba(z))
    print(f"r={r} {w:8s} p={np.round(p, 4)[0]} {c.predict(z)[0]}",
          f"t={g.predict(z)[0]:.3f} {ok}")
