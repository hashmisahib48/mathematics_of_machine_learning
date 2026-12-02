# Our Lasso and scikit-learn's Lasso on two data sets
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn import linear_model
from lasso import Lasso

deliveries = ([[2, 1], [4, 2], [5, 1], [7, 3], [9, 2]],
              [14, 23, 24, 35, 38])      # Examples 3.4-2 and 3.4-3
diabetes = load_diabetes(return_X_y=True)
for name, (X, y), alphas in [("deliveries", deliveries, [2, 1]),
                             ("diabetes", diabetes, [0.1, 1])]:
    for alpha in alphas:
        ours = Lasso(alpha=alpha).fit(X, y)
        sk = linear_model.Lasso(alpha=alpha).fit(X, y)
        dw = np.abs(ours.coef_ - sk.coef_).max()
        w = ours.coef_.round(4) + 0.0
        print(f"{name}, alpha {alpha}:", w if len(w) < 3 else
              f"{np.count_nonzero(w)} of 10 non-zero")
        print("   intercept_", round(ours.intercept_, 4),
              f"  max |dw| {dw:.0e}")
        print("   n_iter_", ours.n_iter_, sk.n_iter_, "  dual_gap_",
              f"{ours.dual_gap_:.1e} {sk.dual_gap_:.1e}")
    if name == "deliveries":
        p = ours.predict([[6, 2]]).round(3)
        print("predict 6 km, 2 stops:", p)
