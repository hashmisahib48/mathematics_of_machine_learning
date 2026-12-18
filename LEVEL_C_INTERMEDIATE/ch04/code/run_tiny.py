"""The five points of Section 4.4: own class, scikit-learn and SciPy."""
import numpy as np
from scipy.cluster.hierarchy import linkage, cophenet, fcluster
from scipy.spatial.distance import pdist
from sklearn import cluster
from sklearn.metrics import adjusted_rand_score as ari
from agglo import AgglomerativeClustering

X = np.array([[0, 0], [1, 0], [2, 2], [4, 2], [5, 5]], float)
for L in ["single", "complete", "average", "ward"]:
    own = AgglomerativeClustering(2, linkage=L).fit(X)
    sk = cluster.AgglomerativeClustering(2, linkage=L,
                                         compute_distances=True).fit(X)
    Z = linkage(X, method=L)
    same = (np.array_equal(own.children_, np.sort(sk.children_, 1))
            and np.allclose(own.distances_, sk.distances_)
            and np.allclose(own.distances_, Z[:, 2])
            and ari(own.labels_, sk.labels_) == 1)
    print(f"{L:8s} h = {own.distances_.round(3)}  {own.labels_}"
          f"  r_c = {cophenet(Z, pdist(X))[0]:.4f}  {same}")
    if L in ("single", "complete"):
        sk.set_params(n_clusters=None, distance_threshold=2).fit(X)
        f = fcluster(Z, t=2, criterion="distance")
        print(f"   t = 2: sklearn {sk.n_clusters_}, fcluster {f.max()}")
