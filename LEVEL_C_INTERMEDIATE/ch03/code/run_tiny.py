"""Examples 3.4-1 to 3.4-3 with the classes of Listings 3.1 and 3.2."""
import numpy as np
from sklearn.datasets import load_iris
from pca import PCA
from ipca import IncrementalPCA, TruncatedSVD

rows = np.array([25, 29, 70, 82, 115, 135]) - 1     # flower numbers
X = load_iris().data[rows][:, 2:]               # petal length, width
p = PCA().fit(X)
print("lambda:", p.explained_variance_.round(4),
      "ratio:", p.explained_variance_ratio_.round(4))
print("v1:", p.components_[0].round(4))
Z = p.transform(X)
print("z1:", Z[:, 0].round(4))
q = PCA(1).fit(X); R = q.inverse_transform(q.transform(X))
w = PCA(1, whiten=True).fit(X).transform(X)
print("E1:", (Z[:, 1] ** 2).sum().round(4), " x_25:", R[0].round(4),
      " whitened:", w[0].round(4))
for k in (2, 1):                                    # two batches
    ip = IncrementalPCA(k).partial_fit(X[:3]).partial_fit(X[3:])
    print(f"ipca k={k}:", ip.explained_variance_.round(6),
          ip.components_[0].round(6))
t = TruncatedSVD(1); T = t.fit_transform(X)
print("tsvd:", t.singular_values_.round(4), t.components_.round(4))
print("t1:", T[:, 0].round(4), "var:", t.explained_variance_.round(4))
