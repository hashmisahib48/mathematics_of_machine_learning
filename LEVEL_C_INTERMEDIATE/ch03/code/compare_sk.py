"""Listings 3.1 and 3.2 against scikit-learn 1.9.1."""
import numpy as np
import scipy.sparse as sp
from sklearn import decomposition as skd
from sklearn.datasets import load_digits, load_wine
from sklearn.preprocessing import StandardScaler
from pca import PCA
from ipca import IncrementalPCA, TruncatedSVD

W = StandardScaler().fit_transform(load_wine().data)
own = PCA(3).fit(W); Z = own.transform(W)
for s in ["full", "covariance_eigh", "arpack", "randomized"]:
    m = skd.PCA(3, svd_solver=s, random_state=0).fit(W)
    dv = np.abs(m.components_ - own.components_).max()
    dz = np.abs(m.transform(W) - Z).max()
    print(f"{s:16s} components {dv:.1e}  scores {dz:.1e}")

X = load_digits().data; b = 200                     # 9 batches
ip = IncrementalPCA(10)
for i in range(0, len(X), b):
    ip.partial_fit(X[i:i + b])
sk = skd.IncrementalPCA(10, batch_size=b).fit(X)
dv = np.abs(ip.components_ - sk.components_).max()
print(f"ipca components {dv:.1e}")
print("ipca lambda_10", ip.explained_variance_[-1].round(3),
      "PCA", PCA(10).fit(X).explained_variance_[-1].round(3))

S = sp.csr_matrix(X)                                 # 49 % zeros
t = TruncatedSVD(5); T = t.fit_transform(S)
sk = skd.TruncatedSVD(5, algorithm="arpack", random_state=0).fit(S)
dv = np.abs(t.components_ - sk.components_).max()
print(f"tsvd components {dv:.1e}")
print("tsvd ratio", sk.explained_variance_ratio_.round(4))
