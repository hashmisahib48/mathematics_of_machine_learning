"""Digits: how many components, and what they rebuild (numbers of Section 3.7)."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X, y = load_digits(return_X_y=True)                  # 1797 x 64 pixels
n, p = X.shape
pca = PCA().fit(X); lam = pca.explained_variance_
print("total variance:", lam.sum().round(1))
print("first ratios:", pca.explained_variance_ratio_[:4].round(4))
for t in (0.5, 0.8, 0.9, 0.95):
    print(f"n_components={t}: k =", PCA(t).fit(X).n_components_)
print("n_components='mle': k =", PCA("mle").fit(X).n_components_)

for k in (2, 10, 21, 29):
    q = PCA(k).fit(X); R = q.inverse_transform(q.transform(X))
    mse = ((X - R) ** 2).mean()
    tail = (n - 1) * lam[k:].sum() / (n * p)        # Eq. 3.2-8
    print(f"k={k:2d}  mse {mse:6.3f}  Eq. 3.2-8 {tail:6.3f}")

Z = PCA(2, whiten=True).fit_transform(X)
print("whitened variances:", Z.var(axis=0, ddof=1).round(4))
