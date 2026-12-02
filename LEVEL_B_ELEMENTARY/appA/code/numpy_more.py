# NumPy tools that Level B adds to those of Level A.
import numpy as np

y = np.array([2, 0, 2, 1, 2])
s = np.where(y == 2, 1.0, -1.0)              # labels to +1 and -1
print("s:", s, " class counts:", np.bincount(y))
Y = np.eye(3)[y]                             # one-hot rows
print("column sums of Y:", Y.sum(axis=0))

z, t = np.array([2.5, -0.4, -1.8]), 1.0
w = np.sign(z) * np.maximum(np.abs(z) - t, 0.0)
print("soft threshold:", w + 0.0, " nonzero at", np.flatnonzero(w))

T = np.array([[1.0, 2.0, 0.5], [800.0, 801.0, 799.0]])
c = T.max(axis=1, keepdims=True)             # shape (2, 1)
E = np.exp(T - c)
print("softmax rows:", (E / E.sum(axis=1, keepdims=True)).round(4))
m = np.array([-800.0, 0.0, 800.0])
print("ln(1 + e^m):", np.logaddexp(0.0, m).round(4).tolist())

S = np.array([[2.0, 1.0], [1.0, 2.0]])
lam, Q = np.linalg.eigh(S)                   # ascending eigenvalues
sign, logdet = np.linalg.slogdet(S)
print("eigenvalues:", lam, " ln|S|:", round(logdet, 4))
print("geometric grid:", np.geomspace(10.0, 0.01, 4))

M = np.zeros((2, 3), dtype=int)
np.add.at(M, ([0, 1, 1, 1], [2, 0, 0, 1]), 1)   # repeats add up
print("table:", M.tolist())
