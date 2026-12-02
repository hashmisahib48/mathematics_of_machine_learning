import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
d = sm.datasets.spector.load_pandas().data
X = StandardScaler().fit_transform(d[["GPA", "TUCE", "PSI"]])
y = d["GRADE"].to_numpy()
Xc = sm.add_constant(X)
logit = sm.Logit(y, Xc).fit(disp=0)
q = logit.predict(Xc)
print("Logit         (b, w):", logit.params.round(3))
for lr, eta0 in [("optimal", 0.01), ("adaptive", 0.1)]:
    c = SGDClassifier(loss="log_loss", penalty=None, learning_rate=lr,
                      eta0=eta0, max_iter=2000, tol=1e-6,
                      random_state=0).fit(X, y)
    p = c.predict_proba(X)[:, 1]
    bw = np.r_[c.intercept_, c.coef_[0]].round(3)
    print(f"SGD {lr:9s} (b, w):", bw,
          f"epochs {c.n_iter_}, max|dP| {np.abs(p - q).max():.3f}")
print("P(up), students 1-3:", q[:3].round(3), p[:3].round(3))
