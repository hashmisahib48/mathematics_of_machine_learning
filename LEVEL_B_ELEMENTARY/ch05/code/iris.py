# Iris: a separable pair against Novikoff's bound, then three species
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from perceptron import Perceptron
from bound import radius_margin

X, y = load_iris(return_X_y=True)
P = X[:, 2:]                                   # petal length, width
setosa = np.where(y == 0, 1, -1)
clf = Perceptron().fit(P, setosa)
R, gamma, u = radius_margin(P, setosa)
print("setosa: mistakes", clf.mistakes_, " w =", clf.coef_[0],
      " b =", clf.intercept_[0])
print(f"R = {R:.3f}  gamma = {gamma:.4f}  bound = {(R/gamma)**2:.0f}")

Xtr, Xte, ytr, yte = train_test_split(
    P, y, test_size=0.3, random_state=0, stratify=y)
for seed in range(5):
    sk = make_pipeline(StandardScaler(),
                       SkPerceptron(random_state=seed)).fit(Xtr, ytr)
    print(f"seed {seed}: n_iter_ {sk[-1].n_iter_:2d}  train "
          f"{sk.score(Xtr, ytr):.3f}  test {sk.score(Xte, yte):.3f}")
avg = make_pipeline(StandardScaler(), SGDClassifier(
    loss="perceptron", penalty=None, learning_rate="constant",
    eta0=1.0, average=True, random_state=0)).fit(Xtr, ytr)
print(f"averaged:          train {avg.score(Xtr, ytr):.3f}  "
      f"test {avg.score(Xte, yte):.3f}")
print("coef_ shape", sk[-1].coef_.shape)
