# Three cultivars of wine from 13 chemical measurements.
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = load_wine(); names = np.array(d.feature_names)
Xtr, Xte, ytr, yte = train_test_split(
    d.data, d.target, test_size=0.3, stratify=d.target, random_state=0)
for C in (0.01, 1.0, 100.0):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C))
    m.fit(Xtr, ytr); P = m.predict_proba(Xte)
    print(f"C = {C:6}: test accuracy {m.score(Xte, yte):.3f},",
          f"log loss {log_loss(yte, P):.3f}")

m = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr)
print(confusion_matrix(yte, m.predict(Xte)).tolist())
W = m[-1].coef_
for k in range(3):
    j = np.argsort(-np.abs(W[k]))[:2]
    print(f"class {k}:", ", ".join(f"{n} {w:+.2f}"
                                   for n, w in zip(names[j], W[k, j])))
