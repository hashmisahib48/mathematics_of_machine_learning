"""Facts about KernelRidge and KernelDensity in scikit-learn 1.9.1, checked on the installed package."""
import inspect, warnings
import numpy as np, sklearn, scipy
from scipy import integrate, stats
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KernelDensity
from sklearn.neighbors._kde import VALID_KERNELS
from sklearn.neighbors import KDTree
from sklearn.metrics.pairwise import PAIRWISE_KERNEL_FUNCTIONS, rbf_kernel
from sklearn.datasets import load_diabetes
print('sklearn', sklearn.__version__, 'scipy', scipy.__version__)
print('KernelRidge', inspect.signature(KernelRidge))
print('KernelDensity', inspect.signature(KernelDensity))
print('kernels KRR', sorted(PAIRWISE_KERNEL_FUNCTIONS))
print('kernels KDE', VALID_KERNELS)
X, y = load_diabetes(return_X_y=True)
# 1 no intercept: linear KRR == Ridge(fit_intercept=False)
for a in [0.1, 1.0]:
    k = KernelRidge(alpha=a).fit(X, y); r = Ridge(alpha=a, fit_intercept=False).fit(X, y)
    print('linear KRR vs Ridge(no int) alpha', a, 'coef diff', np.abs(X.T @ k.dual_coef_ - r.coef_).max(),
          'pred diff', np.abs(k.predict(X) - r.predict(X)).max())
# prediction = K @ dual_coef_, far away -> 0
k = KernelRidge(alpha=1.0, kernel='rbf').fit(X, y)
print('rbf far prediction', k.predict(X[:1] + 100)[0], 'ymean', y.mean())
print('dual_coef = (y - f)/alpha', np.abs(k.dual_coef_ - (y - k.predict(X)) / 1.0).max())
# gamma None -> 1/n_features
K1 = KernelRidge(kernel='rbf')._get_kernel(X); print('gamma None = 1/p', np.abs(K1 - rbf_kernel(X, gamma=1 / X.shape[1])).max())
print('coef0 default', KernelRidge().coef0, 'degree', KernelRidge().degree)
print('alpha=0 accepted:', end=' ');
try: KernelRidge(alpha=0).fit(X[:5], y[:5]); print('yes')
except Exception as e: print('no', type(e).__name__)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); KernelRidge(alpha=0).fit(np.ones((3, 1)), [1, 2, 3]); print('singular warns:', [str(x.message)[:40] for x in w])
# multi-target alpha array
Y = np.c_[y, y / 2]; m = KernelRidge(alpha=[1, 10], kernel='rbf').fit(X, Y); print('multi alpha dual shape', m.dual_coef_.shape)
print('sample_weight in fit', 'sample_weight' in inspect.signature(KernelRidge.fit).parameters)
# KDE: bandwidth rules, no scaling by spread
for n, d in [(100, 1), (442, 2)]:
    Z = np.random.default_rng(0).normal(size=(n, d))
    for rule in ['scott', 'silverman']:
        b1 = KernelDensity(bandwidth=rule).fit(Z).bandwidth_; b2 = KernelDensity(bandwidth=rule).fit(1000 * Z).bandwidth_
        print('rule', rule, n, d, round(b1, 6), 'scaled data same:', b1 == b2,
              'formula', round(n ** (-1 / (d + 4)) if rule == 'scott' else (n * (d + 2) / 4) ** (-1 / (d + 4)), 6))
# scipy gaussian_kde multiplies by the data covariance
z = np.random.default_rng(1).normal(5, 3, 100); g = stats.gaussian_kde(z)
print('scipy factor', g.factor, 'scott n^-1/5', 100 ** -0.2, 'scipy bw (std units)', np.sqrt(g.covariance[0, 0]), 'sd*factor', z.std(ddof=1) * g.factor)
# normalising constants: 1-D integrals of exp(score_samples)
for ker in VALID_KERNELS:
    kd = KernelDensity(kernel=ker, bandwidth=0.7).fit([[0.0]])
    I = integrate.quad(lambda t: np.exp(kd.score_samples([[t]]))[0], -12, 12, points=[-0.7, 0, 0.7], limit=400)[0]
    p0 = np.exp(kd.score_samples([[0.0]]))[0]
    print('kernel', ker, 'integral', round(I, 6), 'K(0)*h', round(p0 * 0.7, 6))
# strict inequality at the edge of compact kernels
kd = KernelDensity(kernel='tophat', bandwidth=1.0).fit([[0.0]]); print('tophat at dist=h', kd.score_samples([[1.0]]))
print('algorithm auto ->', KernelDensity()._choose_algorithm('auto', 'euclidean'))
kd = KernelDensity(bandwidth=0.5).fit(X); print('tree type', type(kd.tree_).__name__)
# score = sum of score_samples; sample only gaussian/tophat
print('score = sum', np.isclose(kd.score(X[:10]), kd.score_samples(X[:10]).sum()))
for ker in ['epanechnikov']:
    try: KernelDensity(kernel=ker).fit(X).sample(2)
    except NotImplementedError: print('sample not implemented for', ker)
# atol / rtol: relative error of the density
Xs = (X - X.mean(0)) / X.std(0); Q = Xs[:200]
ex = KernelDensity(bandwidth=1.0).fit(Xs).score_samples(Q)
for rt in [1e-3, 1e-1]:
    ap = KernelDensity(bandwidth=1.0, rtol=rt).fit(Xs).score_samples(Q)
    print('rtol', rt, 'max rel err', np.abs(np.expm1(ap - ex)).max())
for bf in [True, False]:
    ap = KernelDensity(bandwidth=1.0, rtol=1e-1, breadth_first=bf).fit(Xs).score_samples(Q); print('bf', bf, np.abs(np.expm1(ap - ex)).max())
ap = KernelDensity(bandwidth=1.0, atol=1e-6).fit(Xs).score_samples(Q); print('atol 1e-6 max abs err', np.abs(np.exp(ap) - np.exp(ex)).max(), 'min dens', np.exp(ex).min())
# brute check exact
from scipy.special import logsumexp
d2 = ((Q[:, None, :] - Xs[None]) ** 2).sum(-1); p = 10
br = logsumexp(-d2 / 2, axis=1) - np.log(len(Xs)) - p / 2 * np.log(2 * np.pi)
print('exact vs brute', np.abs(ex - br).max())
# cosine kernel normalisation by dimension
from scipy.special import gammaln
for d in [1, 2, 3, 4]:
    kd = KernelDensity(kernel='cosine', bandwidth=1.0).fit(np.zeros((1, d)))
    S = np.exp(np.log(2) + d / 2 * np.log(np.pi) - gammaln(d / 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        I = integrate.quad(lambda r: S * r ** (d - 1) * np.exp(kd.score_samples(np.r_[r, np.zeros(d - 1)][None]))[0], 0, 1)[0]
    print('cosine d', d, 'integral', round(I, 4))
# precision of the tree sums: an exactly zero tophat density, and far-away digits
Z2 = (X[:, 2:4] - X[:, 2:4].mean(0)) / X[:, 2:4].std(0); q = np.array([[0.44, 0.22 * 0 + 0.0]])
from sklearn.datasets import load_digits
from sklearn.metrics.pairwise import euclidean_distances
Xd, yd = load_digits(return_X_y=True); A, Q = Xd[yd == 3], Xd[yd == 0]
for h in [1, 2, 4, 8]:
    S_ = KernelDensity(bandwidth=h).fit(A).score_samples(Q)
    B_ = logsumexp(-euclidean_distances(Q, A, squared=True) / (2 * h * h), 1) - np.log(len(A)) - 32 * np.log(2 * np.pi * h * h)
    print('digits h', h, 'max |error| of log density %.3g' % np.abs(S_ - B_).max())
Xg = np.random.default_rng(0).normal(size=(400, 2)); kt = KernelDensity(kernel='tophat', bandwidth=0.2).fit(Xg)
g = np.random.default_rng(1).uniform(-4, 4, (2000, 2)); dm = euclidean_distances(g, Xg).min(1); s = kt.score_samples(g)
print('tophat: queries with no point within h:', np.sum(dm > 0.2), 'of which finite score', np.sum(np.isfinite(s[dm > 0.2])), 'max such', s[dm > 0.2][np.isfinite(s[dm > 0.2])].max() if np.isfinite(s[dm > 0.2]).any() else None)
