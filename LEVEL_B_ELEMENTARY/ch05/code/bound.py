# Radius R, largest margin gamma and Novikoff's bound (R/gamma)^2
import numpy as np
from scipy.optimize import minimize


def radius_margin(X, y):
    Xa = np.column_stack([X, np.ones(len(X))])   # x~ = (x, 1)
    R = np.sqrt((Xa ** 2).sum(axis=1)).max()
    s = np.where(y == np.unique(y)[1], 1.0, -1.0)
    cons = {"type": "ineq", "fun": lambda v: s * (Xa @ v) - 1}
    v0 = np.linalg.lstsq(Xa, s, rcond=None)[0]   # starting point
    v = minimize(lambda v: v @ v, v0, jac=lambda v: 2 * v,
                 constraints=[cons], method="SLSQP",
                 options={"ftol": 1e-12, "maxiter": 500}).x
    return R, 1 / np.linalg.norm(v), v / np.linalg.norm(v)


if __name__ == "__main__":
    X = np.array([[3, 5], [0, 1], [2, 4], [5, 4], [1, 1], [0, 0]])
    y = np.array([1, -1, 1, 1, -1, -1])
    R, gamma, u = radius_margin(X, y)
    print(f"R^2 = {R**2:.4f}   gamma = {gamma:.4f}")
    print("best u =", np.round(u, 4) + 0.0)
    print(f"bound (R/gamma)^2 = {(R / gamma) ** 2:.2f}")
