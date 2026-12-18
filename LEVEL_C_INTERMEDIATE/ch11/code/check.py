"""Listings 11.1 and 11.2 against scikit-learn (breast cancer)."""
import numpy as np
from sklearn import ensemble as E, inspection
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import bagging, forest

X, y = load_breast_cancer(return_X_y=True)
Xa, Xb, ya, yb = train_test_split(X, y, random_state=0)
sk = dict(oob_score=True, random_state=0)
pairs = [(bagging.BaggingClassifier(50, random_state=0),
          E.BaggingClassifier(n_estimators=50, **sk)),
         (forest.RandomForestClassifier(random_state=0),
          E.RandomForestClassifier(**sk)),
         (forest.ExtraTreesClassifier(random_state=0),
          E.ExtraTreesClassifier(bootstrap=True, **sk))]
for a, b in pairs:
    a.fit(Xa, ya), b.fit(Xa, ya)
    same = all(np.array_equal(s.tree_.threshold, t.tree_.threshold)
               for s, t in zip(a.estimators_, b.estimators_))
    dp = abs(a.predict_proba(Xb) - b.predict_proba(Xb)).max()
    do = abs(a.oob_decision_function_ - b.oob_decision_function_).max()
    print(f"{type(b).__name__[:-10]:12s} trees {same}  proba {dp:.0e}"
          f"  oob {do:.0e}  {a.oob_score_:.4f} {b.oob_score_:.4f}")
rf = pairs[1][1]
mine = forest.permutation_importance(rf, Xb, yb, n_repeats=5, seed=0)
skl = inspection.permutation_importance(rf, Xb, yb, random_state=0)
print("permutation importances, largest difference",
      abs(mine - skl.importances).max())
