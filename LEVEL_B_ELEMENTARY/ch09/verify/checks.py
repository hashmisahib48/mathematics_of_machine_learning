"""Checks of the formulas of 9.2 and the facts of 9.6 against scikit-learn 1.9.1."""
import sys, os, numpy as np, warnings, inspect
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from sklearn.datasets import load_wine, load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L, QuadraticDiscriminantAnalysis as Q
from sklearn.covariance import ledoit_wolf_shrinkage, shrunk_covariance, empirical_covariance
from scipy.linalg import eigh
from lda import LDA
print('signatures', inspect.signature(L), inspect.signature(Q), sep='\n ')
X, y = load_wine(return_X_y=True); n, p = X.shape; K = 3
l = L(store_covariance=True).fit(X, y)
# pooled covariance = within scatter / n (default priors)
W = sum((X[y == k] - X[y == k].mean(0)).T @ (X[y == k] - X[y == k].mean(0)) for k in range(K)) / n
print('pooled = scatter/n:', np.allclose(W, l.covariance_))
# between scatter rank and total = within + between
mu = X.mean(0); pi = np.bincount(y) / n; M = np.array([X[y == k].mean(0) for k in range(K)])
SB = sum(pi[k] * np.outer(M[k] - mu, M[k] - mu) for k in range(K))
print('rank S_B', np.linalg.matrix_rank(SB), ' total = within + between:', np.allclose(empirical_covariance(X), W + SB))
lam, V = eigh(SB, W); lam = lam[::-1]; V = V[:, ::-1]
print('eigenvalues', lam[:3].round(4), ' ratio', (lam[:2] / lam.sum()).round(4))
v = V[:, 0]; print('Fisher ratio at v1', round(v @ SB @ v / (v @ W @ v), 4), ' v^T S_W v', round(v @ W @ v, 6))
rng = np.random.default_rng(0); R = [(u @ SB @ u) / (u @ W @ u) for u in rng.normal(size=(20000, p))]
print('max ratio of 20000 random directions', round(max(R), 4))
# Ledoit-Wolf formula of Eq. 9.2-14 against sklearn
Z = X[y == 0]; Z = (Z - Z.mean(0)) / Z.std(0); m = Z.shape[0]
S = Z.T @ Z / m; muS = np.trace(S) / p
d2 = np.sum((S - muS * np.eye(p)) ** 2) / p
b2 = sum(np.sum((np.outer(z, z) - S) ** 2) for z in Z) / (m ** 2 * p)
print('LW alpha formula', round(min(b2, d2) / d2, 6), ' sklearn', round(ledoit_wolf_shrinkage(Z), 6))
S0 = empirical_covariance(X[y == 0]); a = 0.3
print('shrunk formula', np.allclose(shrunk_covariance(S0, a), (1 - a) * S0 + a * np.trace(S0) / p * np.eye(p)))
la = L(solver='lsqr', shrinkage='auto').fit(X, y)
for k in range(K):
    Zk = X[y == k]; sc = Zk.std(0); al = ledoit_wolf_shrinkage((Zk - Zk.mean(0)) / sc); print(' class', k, 'auto alpha', round(al, 4))
# priors weight the class covariances
lp = L(solver='lsqr', priors=[0.2, 0.3, 0.5]).fit(X, y)
Sk = [empirical_covariance(X[y == k]) for k in range(K)]
print('covariance_ = sum priors_k Sigma_k:', np.allclose(lp.covariance_, sum(w * s for w, s in zip([.2, .3, .5], Sk))))
# lsqr intercept formula
print('intercept formula:', np.allclose(L(solver='lsqr').fit(X, y).intercept_, np.log(pi) - 0.5 * np.sum(np.linalg.solve(W, M.T).T * M, 1)))
# QDA covariance divisor n_k and reg_param form
Xi, yi = load_iris(return_X_y=True)
q = Q(store_covariance=True, reg_param=0.2).fit(Xi, yi)
C0 = empirical_covariance(Xi[yi == 0]); print('QDA cov = 0.8 Sigma_0 + 0.2 I:', np.allclose(q.covariance_[0], 0.8 * C0 + 0.2 * np.eye(4)))
# binary coef_ shape
lb = L().fit(X[y < 2], y[y < 2]); print('binary coef_ shape', lb.coef_.shape, 'intercept_', lb.intercept_.shape)
try: L(solver='svd', shrinkage='auto').fit(X, y)
except Exception as e: print('svd + shrinkage:', type(e).__name__, e)
try: L(solver='lsqr').fit(X, y).transform(X)
except Exception as e: print('lsqr transform:', type(e).__name__, e)
try: L(n_components=3).fit(X, y)
except Exception as e: print('n_components=3:', type(e).__name__, e)
# tiny-example extras: accuracy of the 8-flower models on all 100 versicolor/virginica
Xi2 = Xi[50:, 2:4]; yi2 = yi[50:] - 1; rows = [0, 1, 2, 3, 50, 51, 52, 53]
from discr import QDA
for nm, mdl in [('LDA', LDA()), ('QDA', QDA()), ('QDA r=0.1', QDA(reg_param=0.1))]:
    mdl.fit(Xi2[rows], yi2[rows]); print('8-flower', nm, 'accuracy on 100 flowers', (mdl.predict(Xi2) == yi2).mean())
# Eq. 9.2-12: LDA = nearest projected mean (K-1 coordinates) corrected by log priors
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L2
lw = LDA().fit(X, y); Zx = lw.transform(X); Mk = (lw.means_ - lw.xbar_) @ lw.scalings_
D = -0.5 * ((Zx[:, None, :] - Mk[None]) ** 2).sum(2) + np.log(lw.priors_)
dd = lw.decision_function(X) - D
print('Eq 9.2-12 nearest-mean form: differences constant per row:', np.ptp(dd, axis=1).max() < 1e-8)
