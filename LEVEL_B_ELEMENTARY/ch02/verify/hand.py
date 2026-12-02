"""Every hand-calculated number printed in the text of Chapter 2 (sections 2.1 to 2.8)."""
import numpy as np
from scipy import stats
from scipy.special import logsumexp, softmax
np.set_printoptions(precision=4, suppress=True)
print('--- 2.1 norms')
w = np.array([3., -4.])
print('L1', np.abs(w).sum(), 'L2', np.sqrt((w**2).sum()), 'Linf', np.abs(w).max())
print('--- 2.2 soft threshold')
z = np.array([2.5, -0.4, -1.8]); lam = 1.0
S = np.sign(z) * np.maximum(np.abs(z) - lam, 0); print('soft', S)
print('ridge z/(1+lam)', z / (1 + lam))
g = np.linspace(-4, 4, 800001)
for zi in z:
    h = 0.5 * (g - zi)**2 + lam * np.abs(g); print(' grid min at', round(g[h.argmin()], 4), 'h=', round(h.min(), 4))
print('s for z=-0.4:', -0.4 / lam)
print('--- 2.3 losses')
X = np.array([[3, .5], [1, .5], [1, 1.5], [0, 2]]); y = np.array([1, 1, 1, -1]); wv = np.array([1., -1]); b = 0.
m = y * (X @ wv + b); print('margins', m)
zo = (m <= 0).astype(float); hi = np.maximum(0, 1 - m); lo = np.log1p(np.exp(-m)); sh = hi**2; pe = np.maximum(0, -m)
for n_, v in [('0-1', zo), ('hinge', hi), ('log', lo), ('sqhinge', sh), ('perc', pe)]: print(n_, v, 'mean', v.mean().round(4))
dh = -1.0 * (m < 1); gh = (dh * y)[:, None] * X; print('hinge grad sum', gh.sum(0), 'mean', gh.mean(0))
dl = -1 / (1 + np.exp(m)); gl = (dl * y)[:, None] * X; print('log grad mean', gl.mean(0))
print('ln2', np.log(2), 'log at 0 / ln2', np.log1p(1) / np.log(2))
print('--- 2.4 softmax')
zz = np.array([2., 1., -1.]); e = np.exp(zz); print('exp', e, 'sum', e.sum()); p = e / e.sum(); print('p', p)
L = logsumexp(zz); print('LSE', L, 'max', zz.max(), 'max+lnK', zz.max() + np.log(3))
print('loss y=2', L - zz[1], 'grad', p - np.array([0, 1, 0]))
print('sigma check K=2', 1 / (1 + np.exp(-(2 - 1))), softmax([2., 1.]))
with np.errstate(over='ignore', invalid='ignore'):
    big = zz + 1000; print('naive', np.exp(big) / np.exp(big).sum())
print('trick', np.exp(big - big.max()) / np.exp(big - big.max()).sum(), 'LSE', logsumexp(big))
print('ln max float', np.log(np.finfo(float).max))
print('--- 2.5 smoothing')
NA = np.array([3, 0, 1, 4.]); NB = np.array([0, 2, 5, 1.])
for a in [0, 1]:
    tA = (NA + a) / (NA.sum() + 4 * a); tB = (NB + a) / (NB.sum() + 4 * a); print('alpha', a, 'thA', tA, 'thB', tB)
x = np.array([1, 1, 0, 2.])
tA = (NA + 1) / 12; tB = (NB + 1) / 12
lA = np.log(0.5) + x @ np.log(tA); lB = np.log(0.5) + x @ np.log(tB); print('log joint', lA, lB)
print('posterior', np.exp(np.array([lA, lB]) - logsumexp([lA, lB])))
print('multinomial coeff', 24 / (1 * 1 * 1 * 2), 'P(x|A)', 12 * np.prod(tA**x), 'P(x|B)', 12 * np.prod(tB**x))
print('bernoulli two-outcome smoothing e.g. (3+1)/(8+2)=', 4 / 10)
print('--- 2.6 covariance')
X = np.array([[1, 2], [2, 1], [3, 4], [4, 3], [5, 5.]]); xb = X.mean(0); Xc = X - xb
S = Xc.T @ Xc / 4; print('mean', xb, 'S\n', S, np.cov(X.T))
Si = np.linalg.inv(S); print('det', np.linalg.det(S), 'inv\n', Si)
for pt in [(5, 5), (5, 1)]:
    d = np.array(pt) - xb; m2 = d @ Si @ d; print(pt, 'eucl', np.linalg.norm(d), 'maha2', m2, 'maha', np.sqrt(m2),
        'pdf', stats.multivariate_normal(xb, S).pdf(pt), 'logpdf', stats.multivariate_normal(xb, S).logpdf(pt))
a = np.array([1, 1]) / np.sqrt(2); print('var of projection a=(1,1)/sqrt2', a @ S @ a, np.var(Xc @ a, ddof=1))
print('MLE divisor n', Xc.T @ Xc / 5)
print('--- 2.7 eigen')
lam, Q = np.linalg.eigh(S); print('eigh', lam, '\n', Q); print('trace', np.trace(S), 'det', np.linalg.det(S))
print('rebuild\n', Q @ np.diag(lam) @ Q.T)
print('frac', lam[::-1] / lam.sum())
print('--- 2.8 Lagrange')
th = np.linspace(0, np.pi, 1801); U = np.c_[np.cos(th), np.sin(th)]; v = np.einsum('ij,jk,ik->i', U, S, U)
print('max var', v.max(), 'at deg', np.degrees(th[v.argmax()]), 'min', v.min())
n = np.array([3, 0, 1, 4.]); print('mle', n / n.sum())
wt = np.array([0.5, -1.]); xx = np.array([2., 1.]); yy = 1; tau = (1 - yy * wt @ xx) / (xx @ xx); wn = wt + tau * yy * xx
print('PA tau', tau, 'w new', wn, 'margin', yy * wn @ xx, 'step', np.linalg.norm(wn - wt))
