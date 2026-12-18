"""Kernel density estimation in log space, Algorithm 10.2."""
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, logsumexp
np.seterr(divide="ignore")                     # log 0 = -inf is wanted

LOGK = {                       # log K(u) for u = distance / h >= 0
    "gaussian": lambda u: -u**2 / 2,
    "tophat": lambda u: np.log(1.0 * (u < 1)),
    "epanechnikov": lambda u: np.log(np.clip(1 - u**2, 0, None)),
    "exponential": lambda u: -u,
    "linear": lambda u: np.log(np.clip(1 - u, 0, None)),
    "cosine": lambda u: np.log(np.cos(np.pi * u / 2) * (u < 1))}

class KernelDensity:
    def __init__(self, bandwidth=1.0, kernel="gaussian"):
        self.bandwidth, self.kernel = bandwidth, kernel

    def fit(self, X):
        self.X_ = np.asarray(X, dtype=float)
        n, d = self.X_.shape
        rule = {"scott": n ** (-1 / (d + 4)),
                "silverman": (n * (d + 2) / 4) ** (-1 / (d + 4))}
        h = self.bandwidth_ = rule.get(self.bandwidth, self.bandwidth)
        K = lambda r: np.exp(LOGK[self.kernel](r)) * r ** (d - 1)
        radial = quad(K, 0, 1)[0] + quad(K, 1, np.inf)[0]
        sphere = np.log(2) + d / 2 * np.log(np.pi) - gammaln(d / 2)
        self.log_norm_ = -(sphere + np.log(radial) + d * np.log(h))
        return self

    def score_samples(self, X):
        Q = np.asarray(X, dtype=float)
        D = np.sqrt(((Q[:, None] - self.X_) ** 2).sum(axis=2))
        L = LOGK[self.kernel](D / self.bandwidth_)
        return logsumexp(L, 1) - np.log(len(self.X_)) + self.log_norm_
