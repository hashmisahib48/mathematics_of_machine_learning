# Listing 2.2  Three Gram matrices of Example 2.2-1 and eigenvalues
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel, sigmoid_kernel

X = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
G = X @ X.T                                  # linear kernel
sq = np.diag(G)[:, None] - 2 * G + np.diag(G)[None, :]
K = np.exp(-0.5 * sq)                        # RBF, gamma = 0.5
print("RBF:", np.allclose(K, rbf_kernel(X, gamma=0.5)), K[0].round(4))
S = np.tanh(1.0 * G - 1.0)                   # sigmoid, r = -1
print("sigmoid:", np.allclose(S, sigmoid_kernel(X, gamma=1, coef0=-1)))
for name, M in [("linear", G), ("RBF", K), ("sigmoid", S)]:
    print(f"{name:8s} eigenvalues", np.linalg.eigvalsh(M).round(4) + 0)
a = np.array([1.0, -1.0, 1.0])
print("a^T S a =", (a @ S @ a).round(4))
d2 = K[0, 0] - 2 * K[0, 2] + K[2, 2]         # feature distance
print("squared distance, features:", d2.round(4), " input:", sq[0, 2])
