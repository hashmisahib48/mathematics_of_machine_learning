# Our SoftmaxRegression against scikit-learn's LogisticRegression.
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from softmax_reg import SoftmaxRegression

x = np.array([[1.4], [1.4], [4.7], [4.5], [6.0], [5.1]])
y = np.array([0, 0, 1, 1, 2, 2])
sk = LogisticRegression(C=1.0, tol=1e-10).fit(x, y)
print("sklearn w:", sk.coef_.ravel().round(4), sk.intercept_.round(4))

X, y = load_wine(return_X_y=True); Z = StandardScaler().fit_transform(X)
ours = SoftmaxRegression(C=1.0).fit(Z, y)
sk = LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(Z, y)
print("wine coef_ shape:", sk.coef_.shape, " max|diff|:",
      f"{np.abs(ours.coef_ - sk.coef_).max():.1e}")
d = ours.predict_proba(Z) - sk.predict_proba(Z)
print(f"probabilities max|diff|: {np.abs(d).max():.1e}")
print("column sums of coef_:", np.abs(sk.coef_.sum(0)).max().round(8))

V = ours.coef_ + 5.0                         # same c in every row
s = SoftmaxRegression(); s.__dict__.update(ours.__dict__, coef_=V)
d = s.predict_proba(Z) - ours.predict_proba(Z)
pen = [round(float(np.sum(A**2)) / 2, 3) for A in (ours.coef_, V)]
print(f"rows + 5: max|dP| {np.abs(d).max():.1e}; penalty", pen)

two = y < 2                                  # two classes only
o2 = SoftmaxRegression(C=1.0).fit(Z[two], y[two])
b2 = LogisticRegression(C=2.0, tol=1e-12).fit(Z[two], y[two])
u = o2.coef_[1] - o2.coef_[0]
print("K = 2: rows", o2.coef_.shape, " max|w1 - w0 - sk|:",
      f"{np.abs(u - b2.coef_[0]).max():.1e}")
