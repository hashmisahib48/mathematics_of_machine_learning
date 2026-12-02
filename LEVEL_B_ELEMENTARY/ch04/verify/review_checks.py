"""Checks for numbers added in the review: sweep factor of Example 4.4-1, Problem 4-3(m)."""
import numpy as np, statsmodels.api as sm
from sklearn.linear_model import ElasticNet, enet_path
from sklearn.preprocessing import StandardScaler
# Example 4.4-1: distance from the minimum after each sweep
c, g, v, l1, l2 = np.array([3.6, 3.0]), 1.8, 2.0, 0.5, 0.5
wst = np.linalg.solve([[v + l2, g], [g, v + l2]], c - l1)
w, prev = np.zeros(2), None
for t in range(1, 6):
    for j in range(2):
        z = c[j] - g * w[1 - j]
        w[j] = np.sign(z) * max(abs(z) - l1, 0) / (v + l2)
    d = np.abs(w - wst).max()
    print(f"sweep {t} dist {d:.5f}", "" if prev is None else f"ratio {d / prev:.4f}")
    prev = d
print("factor (g/(v+l2))^2 =", round((g / (v + l2)) ** 2, 4))
# Problem 4-3(m)
d = sm.datasets.statecrime.load_pandas().data
f = ["murder", "hs_grad", "poverty", "single", "white", "urban"]
Z = StandardScaler().fit_transform(d[f]); yc = (d.violent - d.violent.mean()).to_numpy()
amax = np.abs(Z.T @ yc).max() / (len(yc) * 0.5)
a = np.geomspace(amax, amax * 1e-3, 100)
k = int(np.argmax(a < 20)) + 1
print(f"alpha_1 {a[0]:.2f} alpha_2 {a[1]:.2f} alpha_100 {a[-1]:.4f} first k<20: {k}")
al, co, _ = enet_path(Z, yc, l1_ratio=0.5, alphas=a[:k])
print("nonzero at alpha_k:", [f[j] for j in np.flatnonzero(co[:, -1])])
