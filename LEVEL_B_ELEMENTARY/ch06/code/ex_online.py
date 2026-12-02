import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss

X, y = load_breast_cancer(return_X_y=True)
Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.25,
                                  stratify=y, random_state=0)
sc = StandardScaler()
opt = dict(loss="log_loss", alpha=0.01, random_state=0)
plain = SGDClassifier(**opt)
avg = SGDClassifier(average=True, **opt)

print("batch  seen      t_  acc plain  acc avg")
for k, i in enumerate(range(0, len(ya), 40), start=1):
    Xb, yb = Xa[i:i + 40], ya[i:i + 40]
    sc.partial_fit(Xb)
    for clf in (plain, avg):
        clf.partial_fit(sc.transform(Xb), yb, classes=[0, 1])
    Z = sc.transform(Xt)
    if k in (1, 2, 3, 5, 9) or i + 40 >= len(ya):
        print(f"{k:5d} {i + len(yb):5d} {plain.t_:7.0f}",
              f"{plain.score(Z, yt):9.3f} {avg.score(Z, yt):8.3f}")

full = SGDClassifier(**opt).fit(sc.transform(Xa), ya)
for name, clf in (("plain", plain), ("avg", avg), ("fit", full)):
    p = clf.predict_proba(Z)[:, 1]
    print(f"{name:5s} test accuracy {clf.score(Z, yt):.3f}",
          f" log loss {log_loss(yt, p):.3f}  epochs {clf.n_iter_}")
