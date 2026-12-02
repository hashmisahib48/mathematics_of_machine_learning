# Problem 2-3(e): BernoulliNB on binarized digits, smoothing with K = 2
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

X, y = load_digits(return_X_y=True)
B = X > 8
for d in (0, 1):
    n = (y == d).sum()
    for j in (24, 36):
        c = B[y == d, j].sum()
        print(f"digit {d}: N = {n}, pixel {j}: {c} images inked > 8,"
              f" theta = {(c + 1) / (n + 2):.4f}")
nb = BernoulliNB(alpha=1.0, binarize=8.0).fit(X, y)
print("sklearn theta 24, 36 (digits 0, 1):",
      np.exp(nb.feature_log_prob_[:2][:, [24, 36]]).round(4))
Xt, Xs, yt, ys = train_test_split(X, y, test_size=0.25, random_state=0,
                                  stratify=y)
for a in (1e-10, 1.0, 100.0):
    acc = BernoulliNB(alpha=a, binarize=8.0).fit(Xt, yt).score(Xs, ys)
    print(f"BernoulliNB alpha {a:g}: test accuracy {acc:.4f}")
print("MultinomialNB alpha 1: test accuracy",
      round(MultinomialNB(alpha=1.0).fit(Xt, yt).score(Xs, ys), 4))
