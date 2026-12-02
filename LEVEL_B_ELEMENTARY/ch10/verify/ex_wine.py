"""Shrunken centroids on the wine data; own class against sklearn."""
import numpy as np
import sklearn.neighbors as sk
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from centroid import NearestCentroid

data = load_wine()
Xtr, Xte, ytr, yte = train_test_split(
    data.data, data.target, test_size=0.3, stratify=data.target,
    random_state=0)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
raw = sk.NearestCentroid().fit(sc.inverse_transform(Xtr), ytr)
print("raw features: test accuracy",
      round(raw.score(sc.inverse_transform(Xte), yte), 3))

print("Delta  kept  test acc  same as sklearn")
for th in [None, 1.0, 3.0, 5.0, 7.0]:
    m = NearestCentroid(shrink_threshold=th).fit(Xtr, ytr)
    ref = sk.NearestCentroid(shrink_threshold=th).fit(Xtr, ytr)
    kept = (np.abs(m.deviations_) > 0).any(axis=0).sum()
    acc = (m.predict(Xte) == yte).mean()
    same = np.array_equal(m.predict(Xte), ref.predict(Xte))
    print(f"{th!s:>5}  {kept:4d}  {acc:8.3f}  {same}")

m = NearestCentroid(shrink_threshold=7.0).fit(Xtr, ytr)
for j in np.flatnonzero((m.deviations_ != 0).any(axis=0)):
    print(f"{data.feature_names[j]:29s}",
          np.round(m.deviations_[:, j], 2) + 0.0)
