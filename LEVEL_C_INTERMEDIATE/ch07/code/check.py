"""The own classes against scikit-learn 1.9.1 on three data sets."""
import numpy as np
from sklearn import cluster
from sklearn.datasets import load_digits, load_iris
from sklearn.preprocessing import StandardScaler
from dbscan import DBSCAN
from affprop import AffinityPropagation

pts = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [3, 0], [4, 0],
       [5, 0], [6, 0], [5, 1], [6, 1], [3, 2]]
iris = StandardScaler().fit_transform(load_iris().data)
data = {"12 points": (np.array(pts, float), [1.2, 1.5, 2.0]),
        "iris": (iris, [0.5, 0.8, 1.0]),
        "digits": (load_digits().data, [20, 22, 25])}
eq = np.array_equal
for name, (X, epss) in data.items():
    same = 0
    for eps in epss:
        for m in (4, 8):
            a = DBSCAN(eps, min_samples=m).fit(X)
            b = cluster.DBSCAN(eps=eps, min_samples=m).fit(X)
            same += eq(a.labels_, b.labels_) and \
                eq(a.core_sample_indices_, b.core_sample_indices_)
    print(f"{name}: DBSCAN {same} of 6 fits identical")
    for lam in (0.5, 0.9):
        a = AffinityPropagation(damping=lam, random_state=0).fit(X)
        b = cluster.AffinityPropagation(damping=lam, random_state=0)
        b.fit(X); ex = a.cluster_centers_indices_
        ok = eq(a.labels_, b.labels_) and \
            eq(ex, b.cluster_centers_indices_)
        print(f"  AP, damping {lam}: {len(ex)} exemplars, "
              f"{a.n_iter_}/{b.n_iter_} iterations, same: {ok}")
