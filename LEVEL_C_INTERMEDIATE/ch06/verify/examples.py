"""Every number of §6.1 and §6.4 (six points, two components)."""
import numpy as np, warnings
from scipy.stats import norm
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
x = np.array([0, 1, 2, 5, 8, 9.]); n = len(x)
def lj(pi, mu, v): return np.log(pi) + norm.logpdf(x[:, None], mu, np.sqrt(v))
def ll(pi, mu, v): return np.log(np.exp(lj(pi, mu, v)).sum(1)).sum()
pi0, mu0, v0 = np.array([.5, .5]), np.array([2., 8.]), np.array([4., 4.])
print('--- Example 6.4-1, E-step at theta0')
print('logistic slope (mu2-mu1)/v =', (mu0[1]-mu0[0])/v0[0], ' midpoint', mu0.mean())
print('exp(1.5*(5-x)) =', np.round(np.exp(1.5*(5-x)), 3))
J = np.exp(lj(pi0, mu0, v0)); p = J.sum(1); R = J / p[:, None]
print('N(x|2,4) =', np.round(norm.pdf(x, 2, 2), 5)); print('N(x|8,4) =', np.round(norm.pdf(x, 8, 2), 5))
print('p(x_i) =', np.round(p, 5)); print('ln p =', np.round(np.log(p), 4), 'sum', round(np.log(p).sum(), 4))
print('r_i2 =', np.round(R[:, 1], 6)); print('r_i1 =', np.round(R[:, 0], 6))
Nk = R.sum(0); print('Nk =', np.round(Nk, 4))
pi1 = Nk / n; mu1 = R.T @ x / Nk; print('sum r x =', np.round(R.T @ x, 4)); print('pi1 =', np.round(pi1, 4), 'mu1 =', np.round(mu1, 4))
S = (R * (x[:, None] - mu1)**2).sum(0); v1 = S / Nk; print('sum r (x-mu)^2 =', np.round(S, 4), 'v1 =', np.round(v1, 4))
print('l0 =', round(ll(pi0, mu0, v0), 4), ' l1 =', round(ll(pi1, mu1, v1), 4))
print('--- Example 6.4-2, Jensen bound')
Lb = (R * (lj(pi1, mu1, v1) - np.log(R))).sum(); print('L(q0, theta1) =', round(Lb, 4))
Q1 = (R * lj(pi1, mu1, v1)).sum(); Q0 = (R * lj(pi0, mu0, v0)).sum(); H = -(R*np.log(R)).sum()
print('Q(theta0) =', round(Q0, 4), ' Q(theta1) =', round(Q1, 4), ' entropy =', round(H, 4), ' Q0+H =', round(Q0+H, 4))
J1 = np.exp(lj(pi1, mu1, v1)); R1 = J1 / J1.sum(1, keepdims=True)
kl = (R * np.log(R / R1)).sum(); print('KL gap l1 - L =', round(kl, 4), round(ll(pi1, mu1, v1) - Lb, 4))
# full run
g = GaussianMixture(2, weights_init=pi0, means_init=mu0[:, None], precisions_init=(1/v0)[:, None, None]).fit(x[:, None])
print('sklearn: n_iter', g.n_iter_, 'lower bound', round(g.lower_bound_, 5), 'converged', g.converged_)
print('  weights', np.round(g.weights_, 3), 'means', np.round(g.means_.ravel(), 3), 'var', np.round(g.covariances_.ravel(), 3))
print('  lower_bounds_ x n', np.round(np.array(g.lower_bounds_) * n, 4))
lK2 = g.score(x[:, None]) * n; print('  l(final) =', round(lK2, 4), ' r(5) =', np.round(g.predict_proba([[5.]]), 3), ' r all', np.round(g.predict_proba(x[:, None])[:, 1], 3))
# own EM iterates (same as sklearn)
pi, mu, v = pi0, mu0, v0; L = []
for t in range(12):
    J = np.exp(lj(pi, mu, v)); L.append(np.log(J.sum(1)).sum()); R_ = J / J.sum(1, keepdims=True)
    Nk_ = R_.sum(0); pi = Nk_/n; mu = R_.T @ x / Nk_; v = (R_*(x[:, None]-mu)**2).sum(0)/Nk_ + 1e-6
print('own loglik sequence', np.round(L, 4)); print('increments', np.round(np.diff(L), 5))
print('--- BIC/AIC K=1 vs K=2')
m1, s1 = x.mean(), x.var(); l1K = norm.logpdf(x, m1, np.sqrt(s1)).sum()
print('K=1 mean', round(m1, 4), 'var', round(s1, 4), 'l', round(l1K, 4), ' check', round(-n/2*(np.log(2*np.pi*s1)+1), 4))
g1 = GaussianMixture(1).fit(x[:, None]); print('  sklearn K=1 bic', round(g1.bic(x[:, None]), 4), 'aic', round(g1.aic(x[:, None]), 4))
print('ln 6 =', round(np.log(6), 4))
for K, l, d in [(1, l1K, 2), (2, lK2, 5)]:
    print(f'K={K} d={d} -2l={-2*l:.4f} AIC={-2*l+2*d:.4f} BIC={-2*l+d*np.log(n):.4f}')
print('  sklearn K=2 bic', round(g.bic(x[:, None]), 4), 'aic', round(g.aic(x[:, None]), 4), 'n_par', g._n_parameters())
print('--- intro: k-means')
km = KMeans(2, n_init=10, random_state=0).fit(x[:, None]); print('k-means centers', np.round(np.sort(km.cluster_centers_.ravel()), 3), 'labels', km.labels_)
print('final responsibilities of component 2 (6 dp):', np.round(g.predict_proba(x[:, None])[:, 1], 6))
print('final weights/means/vars 4dp', np.round(g.weights_, 4), np.round(g.means_.ravel(), 4), np.round(g.covariances_.ravel(), 4))
for q in [3., 3.5, 4.]: print('new value', q, 'r2 =', np.round(g.predict_proba([[q]])[0, 1], 3), ' density', np.round(np.exp(g.score_samples([[q]]))[0], 4))
