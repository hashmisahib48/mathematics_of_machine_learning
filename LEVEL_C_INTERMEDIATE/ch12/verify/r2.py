"""AdaBoost.R2, Algorithm 12.2, with depth-3 regression trees (checked by r2_check.py)."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor

class AdaBoostRegressor:
    def __init__(self, n_estimators=50, learning_rate=1.0,
                 loss="linear", random_state=None):
        self.M, self.nu, self.loss = n_estimators, learning_rate, loss
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state); n = len(y)
        w = np.full(n, 1 / n); H, A = [], []
        for m in range(self.M):
            w = np.clip(w, np.finfo(float).eps, None)
            seed = rng.randint(2**31 - 1)
            h = DecisionTreeRegressor(max_depth=3, random_state=seed)
            i = rng.choice(n, n, p=w)            # weighted bootstrap
            e = np.abs(h.fit(X[i], y[i]).predict(X) - y)
            L = e / e.max(); L = {"linear": L, "square": L**2,
                "exponential": 1 - np.exp(-L)}[self.loss]
            Lbar = np.sum(w * L)
            if Lbar >= 0.5: break
            beta = Lbar / (1 - Lbar)
            H.append(h); A.append(-self.nu * np.log(beta))
            w = w * beta ** ((1 - L) * self.nu); w /= w.sum()
        self.estimators_, self.estimator_weights_ = H, np.array(A)
        return self

    def predict(self, X):                        # weighted median
        P = np.array([h.predict(X) for h in self.estimators_]).T
        k = np.argsort(P, axis=1); r = np.arange(len(P))[:, None]
        c = self.estimator_weights_[k].cumsum(axis=1)
        j = (c >= 0.5 * c[:, -1:]).argmax(axis=1)[:, None]
        return P[r, k[r, j]].ravel()
