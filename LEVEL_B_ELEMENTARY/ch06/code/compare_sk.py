import warnings
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn import linear_model as lm
from sgd import SGDClassifier
from pa import pa_fit
warnings.simplefilter("ignore")

X4 = np.array([[1, 2], [2, 0], [-1, 1], [0, -2.]])
y4 = np.array([1, 1, -1, -1])
opt = dict(shuffle=False, max_iter=1, tol=None)

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)
for loss, lr in [("hinge", "optimal"), ("log_loss", "constant")]:
    a = SGDClassifier(loss=loss, learning_rate=lr).fit(X, y)
    b = lm.SGDClassifier(loss=loss, learning_rate=lr,
                         shuffle=False).fit(X, y)
    print(f"{loss:8s} max|dw| = {np.abs(a.coef_ - b.coef_).max():.1e}",
          f" epochs {a.n_iter_} {b.n_iter_}  t {a.t_} {b.t_:.0f}")

for kind in ["pa1", "pa2"]:
    w, _ = pa_fit(X4, y4, C=0.4, kind=kind)
    sk = lm.SGDClassifier(learning_rate=kind, eta0=0.4, penalty=None,
                          fit_intercept=False, **opt).fit(X4, y4)
    print(f"Ex 6.4-2 {kind}: {w.round(4)}  sk {sk.coef_[0].round(4)}")

s = np.where(y == 1, 1.0, -1.0)
w, b = pa_fit(X, s, C=1.0, kind="pa1", fit_intercept=True)
sgd = lm.SGDClassifier(learning_rate="pa1", eta0=1.0, penalty=None,
                       **opt).fit(X, y)
old = lm.PassiveAggressiveClassifier(C=1.0, **opt).fit(X, y)
d1 = np.abs(w - sgd.coef_).max()
d2 = np.abs(sgd.coef_ - old.coef_).max()
print(f"PA-I cancer: ours - SGD {d1:.1e}, SGD - deprecated {d2:.1e}")
