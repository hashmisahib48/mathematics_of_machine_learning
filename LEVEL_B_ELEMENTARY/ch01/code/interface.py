# The estimator interface: transform, predict_proba, partial_fit.
import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB

X, y = load_wine(return_X_y=True)
S = StandardScaler().fit(X).transform(X)    # a transformer's output
print("column 0, mean and sd:", abs(S[:, 0].mean()).round(3),
      S[:, 0].std().round(3))
nb = GaussianNB().fit(S, y)                 # one call, all 178 wines
P = nb.predict_proba(S[[43, 70]])           # two uncertain wines
print("probabilities:", P.round(3).tolist(), "sums:", P.sum(axis=1))

order = np.random.default_rng(0).permutation(len(y))
nb2 = GaussianNB()
for batch in np.array_split(order, 4):      # four batches of wines
    nb2.partial_fit(S[batch], y[batch], classes=[0, 1, 2])
print("wines seen:", int(nb2.class_count_.sum()),
      "same means:", np.allclose(nb.theta_, nb2.theta_),
      "same variances:", np.allclose(nb.var_, nb2.var_))
nb.set_params(var_smoothing=1e-3)           # change a hyperparameter
print("var_smoothing:", nb.get_params()["var_smoothing"])
