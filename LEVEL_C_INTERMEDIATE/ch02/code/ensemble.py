# Listing 2.3  Bootstrap, variance of an average, Example 2.6-1
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

x, y = np.arange(1.0, 7.0), np.array([1.0, 2, 3, 6, 9, 9])
rng = np.random.default_rng(0)
idx = rng.integers(0, 6, size=(100000, 6))   # 100 000 resamples
print("bootstrap SE of mean:", y[idx].mean(1).std(ddof=1).round(4),
      " sigma/sqrt(n):", (y.std() / np.sqrt(6)).round(4))

rho, B = 0.4, 10                             # sigma^2 = 1
C = rho + (1 - rho) * np.eye(B)
Z = rng.multivariate_normal(np.zeros(B), C, size=200000)
print("Var of average:", Z.mean(1).var().round(4),
      " formula:", rho + (1 - rho) / B)
def stump(x, r):                             # best single split
    fits = []
    for t in x[:-1] + 0.5:
        h = np.where(x < t, r[x < t].mean(), r[x > t].mean())
        fits.append((((r - h) ** 2).sum(), t, h))
    return min(fits, key=lambda f: f[0])
F = np.full(6, y.mean())
for m in (1, 2):
    sse, t, h = stump(x, y - F)              # fit -gradient
    F = F + h
    print(f"round {m}: split {t}, leaves {h[0]:+.2f} {h[-1]:+.2f},"
          f" SSE {sse}")
gb = GradientBoostingRegressor(n_estimators=2, learning_rate=1.0,
                               max_depth=1).fit(x[:, None], y)
print("F_2:", F, " scikit-learn:", gb.predict(x[:, None]))
