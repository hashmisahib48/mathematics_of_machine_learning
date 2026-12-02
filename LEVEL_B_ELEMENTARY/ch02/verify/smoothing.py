# Laplace smoothing of word counts, checked against MultinomialNB
import numpy as np
from scipy.special import logsumexp
from sklearn.naive_bayes import MultinomialNB

N = np.array([[3, 0, 1, 4],                    # word counts, class A
              [0, 2, 5, 1]])                   # word counts, class B
alpha, K = 1.0, N.shape[1]
theta = (N + alpha) / (N.sum(axis=1, keepdims=True) + alpha * K)
print("theta, Eq. 2.5-4:\n", theta.round(4))

x = np.array([1, 1, 0, 2])                     # a new document
log_joint = np.log([0.5, 0.5]) + np.log(theta) @ x
post = np.exp(log_joint - logsumexp(log_joint))
print("log joint:", log_joint.round(4), " posterior:", post.round(4))

nb = MultinomialNB(alpha=1.0).fit(N, [0, 1])
same = np.allclose(np.exp(nb.feature_log_prob_), theta)
print("sklearn theta equal:", same)
print("sklearn posterior:  ", nb.predict_proba([x]).round(4))
