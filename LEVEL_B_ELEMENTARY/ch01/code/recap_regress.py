# Level A regression and clustering on the wine data.
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from sklearn.cluster import KMeans

X, y = load_wine(return_X_y=True)
a, Z = X[:, 0], X[:, 1:]          # alcohol from the other 12
Z_tr, Z_te, a_tr, a_te = train_test_split(Z, a, test_size=0.25,
                                          random_state=0)
for est in [LinearRegression(), Ridge(alpha=10.0),
            SGDRegressor(random_state=0)]:
    pipe = make_pipeline(StandardScaler(), est).fit(Z_tr, a_tr)
    w = pipe[-1].coef_
    print(f"{type(est).__name__:16s} test R2 = "
          f"{pipe.score(Z_te, a_te):.3f}  sum|w| = {abs(w).sum():.3f}")

S = StandardScaler().fit_transform(X)          # all 13 features
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(S)
table = np.zeros((3, 3), dtype=int)            # cultivar x cluster
np.add.at(table, (y, km.labels_), 1)
print("cultivar by cluster:", table.tolist())
