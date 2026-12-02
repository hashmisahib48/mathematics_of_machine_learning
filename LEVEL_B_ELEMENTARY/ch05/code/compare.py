# Our class, scikit-learn's Perceptron and the equivalent SGDClassifier
import numpy as np
from sklearn.linear_model import Perceptron, SGDClassifier
import perceptron as ours

X = np.array([[3, 5], [0, 1], [2, 4], [5, 4], [1, 1], [0, 0]])
y = np.array([1, -1, 1, 1, -1, -1])
models = {
    "ours": ours.Perceptron(),
    "Perceptron": Perceptron(shuffle=False),
    "SGDClassifier": SGDClassifier(loss="perceptron", penalty=None,
                                   learning_rate="constant", eta0=1.0,
                                   shuffle=False),
}
for name, m in models.items():
    m.fit(X, y)
    print(f"{name:14s} w = {m.coef_[0]}  b = {m.intercept_[0]:5.1f}"
          f"  n_iter_ = {m.n_iter_}")
sk = models["Perceptron"]
print("t_ =", sk.t_, " n_iter_ * n + 1 =", sk.n_iter_ * len(y) + 1)
small = Perceptron(shuffle=False, eta0=0.1).fit(X, y)
print(f"eta0 = 0.1:     w = {small.coef_[0]}"
      f"  b = {small.intercept_[0]:.1f}")
mixed = Perceptron().fit(X, y)                 # shuffle=True
print(f"shuffled:       w = {mixed.coef_[0]}"
      f"  b = {mixed.intercept_[0]:.1f}  score {mixed.score(X, y)}")
Xor, yor = [[0, 0], [1, 0], [0, 1], [1, 1]], [-1, 1, 1, -1]
xor = ours.Perceptron(max_iter=5).fit(Xor, yor)   # Example 5.4-3
print("XOR: mistakes per epoch", xor.mistakes_, " w =", xor.coef_[0])
