# Our code against scikit-learn: thermometers, twins, diabetes path
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn import linear_model as lm
from enet import ElasticNet, enet_path

X = np.array([[18, 18], [19, 19], [20, 20], [21, 22], [22, 21]])
y = np.array([6, 9, 10, 11, 14])
for est in (ElasticNet, lm.ElasticNet):              # Example 4.4-1
    m = est(alpha=1.0, l1_ratio=0.5, tol=1e-8).fit(X, y)
    print(f"w, b, sweeps: {m.coef_.round(4)} {m.intercept_:.3f}",
          m.n_iter_)
X2 = np.column_stack([X[:, 0], X[:, 0]])          # Example 4.4-2
for a, r in [(0.5, 1.0), (1.0, 0.5)]:
    w = ElasticNet(a, r, tol=1e-8).fit(X2, y).coef_
    print(f"twins, l1_ratio={r}:", w.round(4))

D, t = load_diabetes(return_X_y=True)
Dc, tc = D - D.mean(axis=0), t - t.mean()       # paths need centering
a1, c1, it = enet_path(Dc, tc, l1_ratio=0.5, alphas=100)
a2, c2, _, it2 = lm.enet_path(Dc, tc, l1_ratio=0.5, alphas=100,
                              return_n_iter=True)
print("alpha_max ours, sklearn:", a1[0].round(4), a2[0].round(4))
print(f"path difference: {np.abs(c1 - c2).max():.1e}")
print("sweeps on path, warm start:", sum(it), sum(it2))
cold = sum(lm.ElasticNet(alpha=a, l1_ratio=0.5).fit(D, t).n_iter_
           for a in a2)
print("sweeps, cold starts:", cold)
