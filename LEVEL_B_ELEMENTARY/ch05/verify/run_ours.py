# Example 5.4-1 and Example 5.4-3 with the class of Listing 5.1
import warnings
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from perceptron import Perceptron

X = np.array([[3, 5], [0, 1], [2, 4], [5, 4], [1, 1], [0, 0]])
y = np.array([1, -1, 1, 1, -1, -1])           # +1 passed, -1 failed
clf = Perceptron().fit(X, y)
print("w =", clf.coef_[0], " b =", clf.intercept_[0])
print("mistakes per epoch:", clf.mistakes_, " n_iter_ =", clf.n_iter_)
print("scores t:", clf.decision_function(X))
print("new student (4, 2):", clf.predict([[4, 2]])[0])

Xor = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])   # Example 5.4-3
yor = np.array([-1, 1, 1, -1])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    xor = Perceptron(max_iter=5).fit(Xor, yor)
print("XOR mistakes:", xor.mistakes_, " w =", xor.coef_[0],
      " b =", xor.intercept_[0])
print("warning:", caught[0].message)
