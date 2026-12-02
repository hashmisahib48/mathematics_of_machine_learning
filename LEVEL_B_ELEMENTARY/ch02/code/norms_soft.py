# Norms, a Minkowski distance, and soft thresholding
import numpy as np
from sklearn.metrics import pairwise_distances

w = np.array([3.0, -4.0])
print("L1, L2, max:", np.abs(w).sum(), np.sqrt(w @ w), np.abs(w).max())
print("np.linalg.norm:", np.array([np.linalg.norm(w, p)
                                for p in (1, 2, np.inf)]))

x, u = np.array([[4.0, -3.0]]), np.array([[1.0, 1.0]])   # x - u = -w
d = [pairwise_distances(x, u, metric="minkowski", p=q).item()
     for q in (1, 2)]
print("Minkowski distances, p = 1, 2:", d)

def soft_threshold(z, lam):
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0) + 0.0

z, lam = np.array([2.5, -0.4, -1.8]), 1.0
print("soft threshold:", soft_threshold(z, lam))
print("ridge shrink  :", z / (1 + lam))

grid = np.linspace(-4, 4, 80001)               # brute-force check
for zi in z:
    h = 0.5 * (grid - zi) ** 2 + lam * np.abs(grid)
    print(f"z = {zi:4.1f}: grid minimizer {grid[h.argmin()]:5.2f}")
