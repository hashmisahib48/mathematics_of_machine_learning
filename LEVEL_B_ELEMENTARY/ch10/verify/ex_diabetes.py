"""Radius neighbors regression on the diabetes data."""
import warnings
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import RadiusNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", "One or more samples")
X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      random_state=0)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
nn = NearestNeighbors().fit(Xtr)
d1 = nn.kneighbors(Xte, n_neighbors=1)[0].ravel()
print("nearest distance: median", round(np.median(d1), 2),
      "max", round(d1.max(), 2))

print("radius  empty  median count  R2 uniform  R2 distance")
for r in [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
    cnt = [len(i) for i in nn.radius_neighbors(Xte, radius=r)[1]]
    r2 = []
    for w in ["uniform", "distance"]:
        m = RadiusNeighborsRegressor(radius=r, weights=w).fit(Xtr, ytr)
        p = m.predict(Xte)
        empty = np.isnan(p)
        r2.append(r2_score(yte, np.where(empty, ytr.mean(), p)))
    print(f"{r:6.1f}  {empty.sum():5d}  {np.median(cnt):12.0f}",
          f"{r2[0]:10.3f}  {r2[1]:11.3f}")
