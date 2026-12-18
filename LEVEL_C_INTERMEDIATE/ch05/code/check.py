"""Own classes against scikit-learn: seven points and the digits."""
import numpy as np
from sklearn import cluster as sk
from sklearn.datasets import load_digits
from kmtools import kmeans_plusplus
from minibatch import MiniBatchKMeans
from bisecting import BisectingKMeans

P = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [8, 0], [10, 6], [12, 0]],
             float)
X = load_digits().data
for D, K in [(P, 3), (X, 10)]:
    for st in ["biggest_inertia", "largest_cluster"]:
        own = [BisectingKMeans(K, s, st).fit(D) for s in range(10)]
        skl = [sk.BisectingKMeans(K, random_state=s,
               bisecting_strategy=st).fit(D) for s in range(10)]
        same = [np.array_equal(a.labels_, b.labels_)
                for a, b in zip(own, skl)]
        print(f"n = {len(D)}, {st}: same labels for {sum(same)} of 10")
rs = np.random.RandomState
same = [np.array_equal(kmeans_plusplus(X, 10, rs(s))[1],
                       sk.kmeans_plusplus(X, 10, random_state=s)[1])
        for s in range(20)]
print("k-means++ seeds equal in", sum(same), "of 20 runs")
for s in range(3):
    a = MiniBatchKMeans(10, batch_size=100, random_state=s).fit(X)
    k = sk.MiniBatchKMeans(10, batch_size=100, random_state=s).fit(X)
    dc = np.abs(a.cluster_centers_ - k.cluster_centers_).max()
    print(f"b = 100, seed {s}: steps {a.n_steps_} {k.n_steps_},"
          f" max|dc| {dc:.0e}, same labels"
          f" {np.array_equal(a.labels_, k.labels_)}")
