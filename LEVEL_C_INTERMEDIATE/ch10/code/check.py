"""Listings 10.1 and 10.2 against scikit-learn."""
import numpy as np, statsmodels.api as sm
from sklearn import kernel_ridge, neighbors
from sklearn.datasets import load_diabetes
from krr import KernelRidge
from kde import KernelDensity

X, y = load_diabetes(return_X_y=True)
for kern in ["linear", "rbf", "poly", "laplacian"]:
    a = KernelRidge(alpha=0.1, kernel=kern).fit(X, y)
    b = kernel_ridge.KernelRidge(alpha=0.1, kernel=kern).fit(X, y)
    d = abs(a.dual_coef_ - b.dual_coef_).max()
    f = abs(a.predict(X) - b.predict(X)).max()
    print(f"KRR {kern:12s} dual_coef_ {d:.0e}   predict {f:.0e}")

v = sm.datasets.nile.load_pandas().data[["volume"]].values
Z1 = (v - v.mean()) / v.std()                     # 1-D, standardized
Z2 = (X[:, 2:4] - X[:, 2:4].mean(0)) / X[:, 2:4].std(0)  # bmi, bp
for kern in ["gaussian", "tophat", "epanechnikov", "exponential",
             "linear", "cosine"]:
    diff = []
    for Z in [Z1, Z2]:
        a = KernelDensity("silverman", kern).fit(Z)
        b = neighbors.KernelDensity(bandwidth="silverman", kernel=kern)
        b.fit(Z)
        diff.append(abs(a.score_samples(Z) - b.score_samples(Z)).max())
    d2 = f"{diff[1]:.0e}" if diff[1] < 1e-9 else f"{diff[1]:.4f}"
    print(f"KDE {kern:12s} log p  d=1 {diff[0]:.0e}   d=2 {d2}")
