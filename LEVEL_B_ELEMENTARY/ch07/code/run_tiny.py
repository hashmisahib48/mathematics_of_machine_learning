# Section 7.4: six iris flowers, petal length only, C = 1.
import numpy as np
from smx import loss_grad
from softmax_reg import SoftmaxRegression

x = np.array([[1.4], [1.4], [4.7], [4.5], [6.0], [5.1]])
y = np.array([0, 0, 1, 1, 2, 2]); Y = np.eye(3)[y]
one = SoftmaxRegression(solver="gd", eta=0.2, max_iter=1).fit(x, y)
J0 = loss_grad(np.zeros((3, 1)), np.zeros(3), x, Y, 1.0)[0]
J1 = loss_grad(one.coef_, one.intercept_, x, Y, 1.0)[0]
print("one step: w =", one.coef_.ravel().round(4),
      " J/n:", round(J0 / 6, 4), "->", round(J1 / 6, 4))

gd = SoftmaxRegression(solver="gd", eta=0.2, max_iter=10**5)
gd.fit(x, y); m = SoftmaxRegression().fit(x, y)
print("gd steps:", gd.n_iter_, "  L-BFGS steps:", m.n_iter_)
w, b = m.coef_.ravel(), m.intercept_
print("w =", w.round(4), " sum", round(w.sum(), 6) + 0.0)
print("b =", b.round(4), " sum", round(b.sum(), 6) + 0.0)
print("P(x = 4.0) =", m.predict_proba([[4.0]]).round(4))
for k, l in [(0, 1), (1, 2)]:
    print(f"boundary {k}/{l}: x =", round((b[k]-b[l]) / (w[l]-w[k]), 3))
print("sum of p_ik =", m.predict_proba(x).sum(axis=0).round(4))
