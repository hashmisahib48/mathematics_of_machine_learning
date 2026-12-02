# Lasso on the Longley data: six nearly collinear features
import warnings
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler

d = sm.datasets.longley.load_pandas().data
X = StandardScaler().fit_transform(d.drop(columns="TOTEMP"))
y = d["TOTEMP"].to_numpy()
print("features  :", " ".join(d.columns[1:]))
ols = LinearRegression().fit(X, y)
print("least sq. :", ols.coef_.round(0), round(ols.score(X, y), 4))

for a, it in [(10, 1000), (100, 1000), (30, 1000), (30, 5000)]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        m = Lasso(alpha=a, max_iter=it).fit(X, y)
    print(f"alpha {a:3d} :", m.coef_.round(0) + 0.0,
          round(m.score(X, y), 4))
    print(f"   max_iter {it}: n_iter_ {m.n_iter_},",
          "warning" if caught else "converged")
