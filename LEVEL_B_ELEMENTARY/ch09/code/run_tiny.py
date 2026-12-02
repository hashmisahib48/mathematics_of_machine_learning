"""Examples 9.4-1 and 9.4-2: eight iris flowers, LDA and QDA."""
import numpy as np
from sklearn.datasets import load_iris
from lda import LDA
from discr import QDA

X, y = load_iris(return_X_y=True)
rows = [50, 51, 52, 53, 100, 101, 102, 103]
x, t = X[rows, 2:4], y[rows] - 1         # petal length, width
z = np.array([[4.8, 1.8]])               # flower 71, a versicolor
np.set_printoptions(precision=4, suppress=True)
lda = LDA().fit(x, t)
w = lda.coef_[1] - lda.coef_[0]
lam = 0.25 * w @ (lda.means_[1] - lda.means_[0])
print("pooled", lda.covariance_.ravel(), " w", w)
print("LDA P(z)", lda.predict_proba(z), " lambda", f"{lam:.4f}")
qda = QDA().fit(x, t)
print("QDA delta", qda.decision_function(z),
      "P", [f"{v:.2e}" for v in qda.predict_proba(z)[0]])
for r in (0.01, 0.1, 0.5):
    print("reg_param", r, QDA(reg_param=r).fit(x, t).predict_proba(z))
