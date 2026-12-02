# Lasso with alpha chosen by cross-validation on the diabetes data
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_diabetes()
X_tr, X_te, y_tr, y_te = train_test_split(
    data.data, data.target, test_size=0.25, random_state=0)

folds = KFold(n_splits=5, shuffle=True, random_state=0)
lasso = make_pipeline(StandardScaler(), LassoCV(cv=folds))
lasso.fit(X_tr, y_tr)
cv = lasso[-1]
print("alpha_   :", round(cv.alpha_, 4))
print("grid     :", len(cv.alphas_), "values from",
      round(cv.alphas_[0], 2), "to", round(cv.alphas_[-1], 4))
zero = [f for f, w in zip(data.feature_names, cv.coef_) if w == 0]
print("nonzero  :", np.count_nonzero(cv.coef_), "of 10; zero:", zero)
for a in [3.0, 6.0]:
    m = make_pipeline(StandardScaler(), Lasso(alpha=a))
    m.fit(X_tr, y_tr)
    kept = [f for f, w in zip(data.feature_names, m[-1].coef_) if w]
    print(f"alpha {a}: keeps", " ".join(kept))
    print("           test R2", round(m.score(X_te, y_te), 4))

ols = make_pipeline(StandardScaler(), LinearRegression())
ols.fit(X_tr, y_tr)
print("test R2  : lasso", round(lasso.score(X_te, y_te), 4),
      " least squares", round(ols.score(X_te, y_te), 4))
