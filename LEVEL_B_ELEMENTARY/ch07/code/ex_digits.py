# Handwritten digits: ten classes, 64 pixels, five solvers.
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True); X = X / 16.0   # pixels in [0, 1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      stratify=y, random_state=0)
ref = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit(Xtr, ytr)
for s in ("lbfgs", "newton-cg", "newton-cholesky", "sag", "saga"):
    m = LogisticRegression(solver=s, max_iter=5000, random_state=0)
    m.fit(Xtr, ytr)
    dw = np.abs(m.coef_ - ref.coef_).max()
    print(f"{s:16} n_iter_ {m.n_iter_[0]:4d}  accuracy",
          f"{m.score(Xte, yte):.4f}  max|dW| {dw:.0e}")
print("coef_ shape", ref.coef_.shape, " test accuracy",
      round(ref.score(Xte, yte), 4))

M = confusion_matrix(yte, ref.predict(Xte)); np.fill_diagonal(M, 0)
i, j = np.unravel_index(np.argsort(-M, axis=None)[:3], M.shape)
print("top errors (true, predicted, count):",
      [(int(a), int(b), int(M[a, b])) for a, b in zip(i, j)])
P = ref.predict_proba(Xte); top = P.max(axis=1)
wrong = ref.predict(Xte) != yte
print("mean top probability: right", top[~wrong].mean().round(3),
      " wrong", top[wrong].mean().round(3))
