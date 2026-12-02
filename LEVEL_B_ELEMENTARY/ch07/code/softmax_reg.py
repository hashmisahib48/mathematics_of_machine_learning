# Softmax regression with the names of scikit-learn (Algorithm 7.1).
import numpy as np
from scipy.optimize import minimize
from smx import softmax, loss_grad


class SoftmaxRegression:
    def __init__(self, C=1.0, solver="lbfgs", eta=0.5,
                 max_iter=1000, tol=1e-8):
        self.C, self.solver, self.eta = C, solver, eta
        self.max_iter, self.tol = max_iter, tol

    def fit(self, X, y):
        X = np.asarray(X, float); n, p = X.shape
        self.classes_, yk = np.unique(y, return_inverse=True)
        K = len(self.classes_); Y = np.eye(K)[yk]; lam = 1 / self.C
        def f(v):                            # mean J and its gradient
            W, b = v[:K * p].reshape(K, p), v[K * p:]
            J, gW, gb = loss_grad(W, b, X, Y, lam)
            return J / n, np.r_[gW.ravel(), gb] / n
        v = np.zeros(K * (p + 1))
        if self.solver == "gd":
            for self.n_iter_ in range(1, self.max_iter + 1):
                J, g = f(v)
                if np.abs(g).max() < self.tol: break
                v = v - self.eta * g
        else:
            opt = dict(maxiter=self.max_iter, gtol=self.tol, ftol=1e-15)
            r = minimize(f, v, jac=True, method="L-BFGS-B", options=opt)
            v, self.n_iter_ = r.x, r.nit
        self.coef_, self.intercept_ = v[:K * p].reshape(K, p), v[K * p:]
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        return softmax(self.decision_function(X))

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]
