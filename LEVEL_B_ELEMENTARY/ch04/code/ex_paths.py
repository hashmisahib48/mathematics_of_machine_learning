# Lasso and elastic-net paths of the diabetes data
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import enet_path
from sklearn.preprocessing import StandardScaler

d = load_diabetes()
Z = StandardScaler().fit_transform(d.data)      # v_j = 1
yc = d.target - d.target.mean()                 # paths do not center
names = np.array(d.feature_names)

for rho in [1.0, 0.5]:
    alphas, coefs, _ = enet_path(Z, yc, l1_ratio=rho, alphas=100)
    first = [np.flatnonzero(c)[0] for c in coefs]   # entry index
    print(f"l1_ratio={rho}: alpha_max={alphas[0]:.2f}")
    print("  order:", " ".join(names[np.argsort(first, kind="stable")]))
    print("  nonzero at k=10,30,50:",
          [int((coefs[:, k] != 0).sum()) for k in (10, 30, 50)])
    print("  s1, s2 at the end:", coefs[4:6, -1].round(2))
