"""Rosenblatt's perceptron, Algorithm 5.1 and Eqs. 5.2-1, 5.2-2."""
import warnings
import numpy as np


class Perceptron:
    def __init__(self, eta0=1.0, max_iter=1000):
        self.eta0, self.max_iter = eta0, max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)                  # two labels
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        w, b = np.zeros(X.shape[1]), 0.0              # Step 1
        self.mistakes_ = []
        for epoch in range(1, self.max_iter + 1):     # Step 2
            m = 0                                     # Step 3
            for xi, si in zip(X, s):
                if si * (xi @ w + b) <= 0:            # Step 4
                    w = w + self.eta0 * si * xi       # Step 5
                    b, m = b + self.eta0 * si, m + 1
            self.mistakes_.append(m)
            if m == 0:                                # Step 6
                break
        else:                                         # Step 7
            warnings.warn("no separating hyperplane found")
        self.coef_, self.intercept_ = w.reshape(1, -1), np.array([b])
        self.n_iter_ = epoch
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_[0] + self.intercept_[0]

    def predict(self, X):
        t = self.decision_function(X)
        return np.where(t > 0, self.classes_[1], self.classes_[0])

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
