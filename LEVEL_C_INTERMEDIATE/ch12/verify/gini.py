"""How often the Gini stump of scikit-learn differs from the stump of smallest weighted error (breast cancer, 100 rounds)."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
X, y = load_breast_cancer(return_X_y=True); Xa, Xb, ya, yb = train_test_split(X, y, stratify=y, random_state=0)
c = AdaBoostClassifier(n_estimators=100, random_state=0).fit(Xa, ya)
def best(X, y, w):
    b = 1.0
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j]); xs = X[o, j]; ys = y[o]; ws = w[o]
        wl1 = np.cumsum(ws * (ys == 1)); wl0 = np.cumsum(ws * (ys == 0)); T1, T0 = wl1[-1], wl0[-1]
        ok = np.r_[xs[1:] != xs[:-1], False]
        e1 = wl1 + (T0 - wl0)          # left -> 0, right -> 1: errors = left ones + right zeros
        e2 = wl0 + (T1 - wl1)          # left -> 1, right -> 0
        b = min(b, e1[ok].min(), e2[ok].min(), T0, T1)
    return b
w = np.ones(len(ya)) / len(ya); gaps = []
for m in range(100):
    w = np.clip(w, np.finfo(float).eps, None)
    h = c.estimators_[m]; wrong = h.predict(Xa) != ya; e = np.average(wrong, weights=w)
    assert abs(e - c.estimator_errors_[m]) < 1e-12
    gaps.append(e - best(Xa, ya, w / w.sum()))
    w = w * np.exp(c.estimator_weights_[m] * wrong); w /= w.sum()
g = np.array(gaps); print('rounds where the Gini stump is worse than the best stump:', np.sum(g > 1e-12), 'of 100; largest gap', g.max(), 'mean gap', g[g > 1e-12].mean())
