# SciPy: distances, hierarchy, sparse SVD, Cholesky, integrals.
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import pdist, cdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.sparse.linalg import svds
from scipy.linalg import cho_factor, cho_solve
from scipy.integrate import quad
from scipy.special import gammaln

X = np.array([[0, 0], [1, 0], [2, 2], [4, 2], [5, 5]], float)
d = pdist(X)                                  # condensed, 10 values
print(d.shape, squareform(d).shape, cdist(X[:1], X).round(3))
Z = linkage(X, method="single")               # the merge table
print(Z[:, 2].round(3), fcluster(Z, t=2, criterion="maxclust"))
print("cophenetic r:", cophenet(Z, d)[0].round(4))

S = sp.csr_matrix([[3.0, 0, 0], [0, 0, 2], [0, 0, 0], [1, 0, 0]])
U, s, Vt = svds(S, k=2, random_state=0)       # the k largest
print(S.nnz, "nonzeros, singular values", np.sort(s)[::-1])
K = np.array([[2.0, 1.0], [1.0, 3.0]])        # positive definite
a = cho_solve(cho_factor(K), np.array([1.0, 2.0]))
print("K a = y:", a, np.allclose(K @ a, [1, 2]))
val, err = quad(lambda r: np.exp(-r ** 2 / 2), 0, np.inf)
print(round(val, 6), round(np.sqrt(np.pi / 2), 6),
      round(gammaln(5.0), 6), round(np.log(24), 6))
