"""Section 6.6: Listing 6.1 against SGDClassifier, log loss, optimal rate."""
import os, sys, warnings
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn import linear_model as lm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'code'))
from sgd import SGDClassifier
warnings.simplefilter("ignore")
X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)
for e in [1, 3, 5, 10, 20]:
    a = SGDClassifier(loss="log_loss", max_iter=e, tol=None).fit(X, y)
    b = lm.SGDClassifier(loss="log_loss", shuffle=False, max_iter=e,
                         tol=None).fit(X, y)
    print(f"{e:3d} epochs: max|dw| = {np.abs(a.coef_ - b.coef_).max():.1e}")
a = SGDClassifier(loss="log_loss").fit(X, y)
b = lm.SGDClassifier(loss="log_loss", shuffle=False).fit(X, y)
print("default stopping rule: epochs", a.n_iter_, b.n_iter_)
