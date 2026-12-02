# Grouping effect on five US macroeconomic aggregates, 1959-2009
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler

d = sm.datasets.macrodata.load_pandas().data
cols = ["realgdp", "realdpi", "pop", "cpi", "m1"]
Z = StandardScaler().fit_transform(d[cols])
y = d["realcons"].to_numpy()
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(200)]
print("smallest correlation:", np.corrcoef(Z.T).min().round(3))
print("        ", "".join(f"{c:>9}" for c in cols), "   R^2")
for nm, m in [("lasso", Lasso(alpha=5.0, max_iter=10**5)),
              ("enet ", ElasticNet(0.2, l1_ratio=0.5, max_iter=10**5))]:
    w, r2 = m.fit(Z, y).coef_, m.score(Z, y)
    W = np.array([m.fit(Z[i], y[i]).coef_ for i in idx])  # bootstrap
    print(nm, "w ", "".join(f"{v + 0.0:9.1f}" for v in w), f"{r2:.4f}")
    print(nm, "sd", "".join(f"{v:9.1f}" for v in W.std(axis=0)))
