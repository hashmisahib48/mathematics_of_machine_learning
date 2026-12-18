# Clusterers, clones, sample weights and ensembles in 1.9.1.
import numpy as np
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_wine
from sklearn.ensemble import AdaBoostClassifier as Ada
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
S = StandardScaler().fit_transform(X)
ag = AgglomerativeClustering(3)
print(np.bincount(ag.fit_predict(S)), hasattr(ag, "predict"))
stump = DecisionTreeClassifier(max_depth=1)
w = np.where(y == 2, 5.0, 1.0)                  # class 2 counts 5x
for sw in (None, w):
    t = clone(stump).fit(S, y, sample_weight=sw)
    print("stump predicts", np.unique(t.predict(S)))
rf = RF(oob_score=True, random_state=0).fit(S, y)
imp = permutation_importance(rf, S, y, random_state=0)
print("OOB accuracy", round(rf.oob_score_, 3), " top features",
      rf.feature_importances_.argmax(), imp.importances_mean.argmax())
ada = Ada(random_state=0).fit(S, y)            # 50 rounds
acc = [np.mean(q == y) for q in ada.staged_predict(S)]
print("AdaBoost accuracy after 1, 5, 50 rounds:",
      [round(float(acc[k]), 3) for k in (0, 4, 49)])
