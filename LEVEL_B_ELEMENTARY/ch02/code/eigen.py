# Covariance, eigenvectors, Mahalanobis distance and a Lagrange check
import numpy as np
from scipy.stats import multivariate_normal

X = np.array([[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]], dtype=float)
mu = X.mean(axis=0)
Xc = X - mu
S = Xc.T @ Xc / (len(X) - 1)                   # Eq. 2.6-1
print("mean:", mu, " S:", S.ravel(), " np.cov agrees:",
      np.allclose(S, np.cov(X.T)))

lam, Q = np.linalg.eigh(S)                     # ascending eigenvalues
print("eigenvalues:", lam)
print("eigenvectors (columns):\n", Q.round(4))
print("Q diag(lam) Q^T == S:", np.allclose(Q @ np.diag(lam) @ Q.T, S))

Si, ld = np.linalg.inv(S), np.log(np.linalg.det(S))
for x in ([5.0, 5.0], [5.0, 1.0]):
    d = np.array(x) - mu
    D2 = d @ Si @ d                            # squared Mahalanobis
    logp = -0.5 * D2 - 0.5 * ld - np.log(2 * np.pi)   # Eq. 2.6-4
    lp = multivariate_normal(mu, S).logpdf(x)  # SciPy check
    print(x, f"Euclid {np.linalg.norm(d):.4f}  Mahal. {np.sqrt(D2):.4f}"
          f"  log p {logp:.4f} ({lp:.4f})")

t = np.linspace(0, np.pi, 1801)                # unit vectors u(t)
U = np.c_[np.cos(t), np.sin(t)]
v = ((U @ S) * U).sum(axis=1)                  # u^T S u for every u
print(f"largest u^T S u = {v.max():.4f}"
      f" at {np.degrees(t[v.argmax()]):.1f} degrees")
