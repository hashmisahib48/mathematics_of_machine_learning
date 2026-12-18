# Listing 2.1  Thin SVD, eigenvectors and Eckart-Young, Example 2.1-1
import numpy as np

X = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
U, d, Vt = np.linalg.svd(X, full_matrices=False)
print("d =", d.round(4), " shapes", U.shape, Vt.shape)
print("U^T U = I:", np.allclose(U.T @ U, np.eye(2)),
      " X = U D V^T:", np.allclose(U @ np.diag(d) @ Vt, X))

lam, V = np.linalg.eigh(X.T @ X)          # ascending order
print("eigenvalues of X^T X:", lam[::-1].round(4),
      " d^2:", (d**2).round(4))

X1 = d[0] * np.outer(U[:, 0], Vt[0])      # rank-one truncation
print("X_1 =", X1.round(4).tolist())
err = ((X - X1) ** 2).sum()
print("||X - X_1||_F^2 =", err.round(4), " d_2^2 =", (d[1]**2).round(4))
rng = np.random.default_rng(0)            # 20 000 unit vectors b;
B = rng.normal(size=(20000, 2))           # the best a for each is Xb
B /= np.linalg.norm(B, axis=1, keepdims=True)
e = min(((X - np.outer(X @ b, b)) ** 2).sum() for b in B)
print("smallest error found:", e.round(6), " >= 4:", e >= 4)
