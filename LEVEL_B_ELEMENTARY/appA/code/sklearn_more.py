# Paths, cross-validated estimators, warnings and online learning.
import warnings
import numpy as np
from sklearn.datasets import load_diabetes, load_wine
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV, lasso_path
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
Z, yc = StandardScaler().fit_transform(X), y - y.mean()
alphas, coefs, _ = lasso_path(Z, yc, alphas=5)   # largest first
print("alphas:", alphas.round(3).tolist())
print("nonzero weights:", (coefs != 0).sum(axis=0))
cv = LassoCV(cv=KFold(5, shuffle=True, random_state=0)).fit(Z, y)
print("alpha_:", round(cv.alpha_, 4), " grid:", len(cv.alphas_))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    Lasso(alpha=0.01, max_iter=2).fit(Z, y)
print("caught:", [type(c.message).__name__ for c in caught])

W, t = load_wine(return_X_y=True)
W = StandardScaler().fit_transform(W)
order = np.random.default_rng(0).permutation(len(t))
sgd = SGDClassifier(loss="log_loss", random_state=0)
for batch in np.array_split(order, 4):       # four batches
    sgd.partial_fit(W[batch], t[batch], classes=[0, 1, 2])
print("seen:", int(sgd.t_ - 1),
      " accuracy:", round(sgd.score(W, t), 3))
sgd.set_params(alpha=0.01)
print("alpha now:", sgd.get_params()["alpha"])
