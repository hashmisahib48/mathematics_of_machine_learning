"""Gaussian mixture fitted by EM (Algorithm 6.1), full covariances."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal as N
from sklearn.cluster import KMeans
class GaussianMixture:
    def __init__(self, n_components=1, *, tol=1e-3, reg_covar=1e-6,
                 max_iter=100, weights_init=None, means_init=None,
                 precisions_init=None, random_state=None):
        self.K, self.tol, self.eps = n_components, tol, reg_covar
        self.max_iter, self.rs = max_iter, random_state
        self.init = (weights_init, means_init, precisions_init)
    def _e_step(self, X):        # ln pi_k + ln N(x_i | mu_k, Sigma_k)
        lj = np.column_stack([np.log(w) + N.logpdf(X, m, S) for w, m, S
              in zip(self.weights_, self.means_, self.covariances_)])
        lp = logsumexp(lj, axis=1)                       # ln p(x_i)
        return lp.mean(), np.exp(lj - lp[:, None])
    def _m_step(self, X, R):
        Nk = R.sum(axis=0); self.weights_ = Nk / len(X)
        self.means_ = R.T @ X / Nk[:, None]
        D = X[:, None, :] - self.means_                  # shape n, K, p
        S = np.einsum('ik,ikj,ikl->kjl', R, D, D) / Nk[:, None, None]
        self.covariances_ = S + self.eps * np.eye(X.shape[1])
    def fit(self, X):
        X = np.asarray(X, float); w, m, P = self.init; L = -np.inf
        if m is None: self._m_step(X, np.eye(self.K)[KMeans(self.K,
                n_init=1, random_state=self.rs).fit_predict(X)])
        else: self.weights_, self.means_, self.covariances_ = (
            np.array(w, float), np.array(m, float), np.linalg.inv(P))
        for self.n_iter_ in range(1, self.max_iter + 1):
            L0 = L; L, R = self._e_step(X); self._m_step(X, R)
            if abs(L - L0) < self.tol: break
        self.converged_, self.lower_bound_ = abs(L - L0) < self.tol, L
        return self
    def predict_proba(self, X): return self._e_step(X)[1]
    def predict(self, X): return self.predict_proba(X).argmax(axis=1)
