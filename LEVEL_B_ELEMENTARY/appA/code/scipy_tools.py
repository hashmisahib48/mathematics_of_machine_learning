# SciPy functions used in Level B.
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize
from scipy.linalg import eigh
from scipy.stats import multivariate_normal

z = np.array([1000.0, 999.0, 997.0])
print("logsumexp:", logsumexp(z).round(4),
      " softmax:", softmax(z).round(4))

def f(v):                                    # value and gradient
    r = v - np.array([1.0, -2.0])
    return r @ r, 2 * r

res = minimize(f, np.zeros(2), jac=True, method="L-BFGS-B")
print("L-BFGS-B:", res.x.round(6), " iterations:", res.nit)

con = {"type": "ineq", "fun": lambda v: v[0] + v[1] - 1}
res = minimize(lambda v: v @ v, np.zeros(2), method="SLSQP",
               constraints=[con])
print("SLSQP:", res.x.round(4))

A = np.array([[4.0, 0.0], [0.0, 1.0]])
B = np.array([[2.0, 0.0], [0.0, 1.0]])
lam, V = eigh(A, B)                          # A v = lam B v
print("generalized eigenvalues:", lam)

g = multivariate_normal(mean=[0, 0], cov=[[2, 1], [1, 2]])
print("log density at (1, 1):", g.logpdf([1, 1]).round(4))
