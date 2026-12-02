"""Checks of statements in the text that are not printed by a listing."""
import numpy as np, warnings
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, enet_path, ElasticNetCV
from sklearn.model_selection import train_test_split
X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
print('least squares test R2 same split', round(LinearRegression().fit(Xtr, ytr).score(Xte, yte), 4))
print('corr s1 s2', np.corrcoef(X[:, 4], X[:, 5])[0, 1].round(3))
T = np.array([[18, 18], [19, 19], [20, 20], [21, 22], [22, 21.]]); t = np.array([6, 9, 10, 11, 14.])
Tc, tc = T - T.mean(0), t - t.mean()
a, c, _ = enet_path(Tc, tc, l1_ratio=0.5, alphas=4000, eps=1e-4, tol=1e-12, max_iter=100000)
nz = np.nonzero(c[1])[0]; print('enet: w2 enters at alpha', a[nz[0]].round(3), '; analytic', 2 * (2.8 + np.sqrt(2.8 ** 2 - 4 * 0.48)) / 2)
a, c, _ = enet_path(Tc, tc, l1_ratio=1.0, alphas=4000, eps=1e-4, tol=1e-12, max_iter=100000)
print('lasso: w2 enters at alpha', a[np.nonzero(c[1])[0][0]].round(3))
try: ElasticNetCV(l1_ratio=0).fit(Tc, tc)
except ValueError as e: print('l1_ratio=0:', str(e)[:60])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); enet_path(Tc, tc, alphas=100); print('warnings with alphas=100:', len(w))
    enet_path(Tc, tc, n_alphas=100); print('n_alphas warning:', str(w[-1].message)[:60])
