"""Listing 12.1 against AdaBoostClassifier of scikit-learn."""
import numpy as np
import sklearn.ensemble as ens
from sklearn import datasets as ds
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from adaboost import AdaBoostClassifier

cases = [(ds.load_breast_cancer, 1, 1.0), (ds.load_wine, 1, 1.0),
         (ds.load_digits, 2, 0.5)]
for load, depth, nu in cases:
    X, y = load(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, stratify=y, random_state=0)
    kw = dict(estimator=DecisionTreeClassifier(max_depth=depth),
              n_estimators=100, learning_rate=nu, random_state=0)
    own = AdaBoostClassifier(**kw).fit(Xa, ya)
    ref = ens.AdaBoostClassifier(**kw).fit(Xa, ya)
    m = len(own.estimators_)
    da = np.abs(own.estimator_weights_ - ref.estimator_weights_[:m])
    de = np.abs(own.estimator_errors_ - ref.estimator_errors_[:m])
    nd = np.sum(own.predict(Xb) != ref.predict(Xb))
    print(f"{load.__name__.split('_')[-1]:>6} d={depth} nu={nu} M={m}"
          f"/{len(ref.estimators_)} alpha {da.max():.0e}"
          f" eps {de.max():.0e} differ {nd}"
          f" acc {np.mean(ref.predict(Xb) == yb):.4f}")
