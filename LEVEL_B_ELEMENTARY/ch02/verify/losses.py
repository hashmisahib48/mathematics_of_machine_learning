# Five classification losses as functions of the margin m = y f(x)
import numpy as np

X = np.array([[3.0, 0.5], [1.0, 0.5], [1.0, 1.5], [0.0, 2.0]])
y = np.array([1, 1, 1, -1])
w, b = np.array([1.0, -1.0]), 0.0

m = y * (X @ w + b)                            # margins, Eq. 2.3-2
losses = {
    "zero-one": 1.0 * (m <= 0),
    "hinge": np.maximum(0, 1 - m),
    "logistic": np.logaddexp(0, -m),           # ln(1 + e^-m)
    "sq. hinge": np.maximum(0, 1 - m) ** 2,
    "perceptron": np.maximum(0, -m),
}
print("margins   ", m)
for name, L in losses.items():
    print(f"{name:10s}", L.round(4), " mean", L.mean().round(4))

dh = -1.0 * (m < 1)                            # dL/dm, hinge
dl = -1.0 / (1.0 + np.exp(m))                  # dL/dm, logistic
for name, d in [("hinge", dh), ("logistic", dl)]:
    g = ((d * y)[:, None] * X).mean(axis=0)    # Eq. 2.3-5
    print(f"mean gradient, {name}:", g.round(4))
