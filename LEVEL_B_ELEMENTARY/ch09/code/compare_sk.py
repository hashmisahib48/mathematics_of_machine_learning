"""Own LDA and QDA against scikit-learn 1.9.1."""
import numpy as np
from sklearn.datasets import load_wine, load_iris
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis as SkLDA,
    QuadraticDiscriminantAnalysis as SkQDA)
from lda import LDA
from discr import QDA

X, y = load_wine(return_X_y=True)
own = LDA().fit(X, y)
for s in ["svd", "lsqr", "eigen"]:
    sk = SkLDA(solver=s).fit(X, y)
    dP = np.abs(sk.predict_proba(X) - own.predict_proba(X)).max()
    dc = sk.coef_ - own.coef_                # K x p differences
    print(f"{s:5s} max|dP| {dP:.0e}  max|dcoef| {abs(dc).max():4.1f}",
          f" rows equal: {np.ptp(dc, axis=0).max() < 1e-8}")
sk = SkLDA().fit(X, y)
print("ratio", sk.explained_variance_ratio_.round(4),
      own.explained_variance_ratio_.round(4), " transform equal:",
      np.allclose(abs(sk.transform(X)), abs(own.transform(X))))
Xi, yi = load_iris(return_X_y=True)
for s, r in [("svd", 0.1), ("eigen", 0.1)]:
    sk = SkQDA(solver=s, reg_param=r).fit(Xi, yi)
    d = [np.abs(sk.predict_proba(Xi) - Q.fit(Xi, yi).predict_proba(Xi))
         .max() for Q in (QDA(reg_param=r), QDA())]
    print(f"QDA {s:5s} reg_param={r}: max|dP| to own r={r} {d[0]:.0e},",
          f"to r=0 {d[1]:.0e}")
