# Further NumPy: SVD, einsum, index helpers, legacy generators.
import numpy as np

X = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
U, d, Vt = np.linalg.svd(X, full_matrices=False)
print(U.shape, d.round(4), np.allclose(X, U * d @ Vt))
print("row norms^2:", np.einsum("ij,ij->i", X, X))
D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
np.fill_diagonal(D, np.inf)                      # no self-pairs
i, j = np.unravel_index(np.argmin(D), D.shape)  # flat -> (i, j)
print("closest pair:", int(i), int(j))
print("block:", D[np.ix_([0, 2], [0, 2])].tolist())

w = np.array([0.1, 0.6, 0.3])                    # weights
u = np.array([0.05, 0.5, 0.95]) * w.sum()
print("drawn:", np.searchsorted(np.cumsum(w), u))
lab, k = np.unique(["b", "a", "b", "c"], return_inverse=True)
print(lab, k, np.argsort([2, 1, 2, 1], kind="stable"))
print(np.r_[[1, 2], [3]], np.c_[X[:2], np.ones(2)].tolist())
print(np.tile(np.eye(2), (1, 2)).astype(int).tolist())
print([len(b) for b in np.array_split(np.arange(178), 4)])
print(np.average([1, 0, 1], weights=[0.2, 0.5, 0.3]))

rs = np.random.RandomState(0)                    # legacy generator
print(rs.randint(10, size=3), rs.choice(5, 2, replace=False))
print(np.finfo(float).eps, np.iinfo(np.int32).max)
