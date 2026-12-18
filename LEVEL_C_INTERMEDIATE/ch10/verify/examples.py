"""Checks of Examples 10.4-1 to 10.4-3 and of the introductory example of Section 10.1."""
from fractions import Fraction as Fr
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
print('--- intro')
x = np.array([1, 2, 4, 5, 7.]); y = np.array([2.0, 3.0, 1.0, 1.5, 3.5])
m = KernelRidge(alpha=0.1, kernel='rbf', gamma=0.5).fit(x[:, None], y)
print('alpha', np.round(m.dual_coef_, 2), 'fit', np.round(m.predict(x[:, None]), 2), 'resid/lam', np.round((y - m.predict(x[:, None])) / 0.1, 2))
print('f(3), f(10)', np.round(m.predict([[3], [10]]), 3))
r = Ridge(alpha=0.1).fit(x[:, None], y); print('ridge line slope %.3f int %.3f R2 %.3f' % (r.coef_[0], r.intercept_, r.score(x[:, None], y)))
print('KRR R2 %.3f' % m.score(x[:, None], y))
print('--- 10.4-1')
X = np.array([[1.], [2], [3]]); t = np.array([1., 3, 2])
w = Fr(13, 15); al = [Fr(int(v)) - w * int(xx) for v, xx in zip(t, X[:, 0])]
print('w', w, 'alpha', al, 'sum alpha x', sum(a * int(xx) for a, xx in zip(al, X[:, 0])))
k = KernelRidge(alpha=1).fit(X, t); print('sklearn dual', k.dual_coef_ * 15, 'w', (X.T @ k.dual_coef_) * 15, Ridge(alpha=1, fit_intercept=False).fit(X, t).coef_ * 15)
K = X @ X.T; print('K', K.tolist(), 'K+I inv*15', np.round(np.linalg.inv(K + np.eye(3)) * 15, 6).tolist())
print('f(4)', k.predict([[4]]), 'resid', t - k.predict(X))
print('--- 10.4-2')
g = np.log(2); X2 = np.array([[0.], [1], [2]]); t2 = np.array([1., 2, 1])
k2 = KernelRidge(alpha=0.5, kernel='rbf', gamma=g).fit(X2, t2)
print('K', np.round(k2._get_kernel(X2), 6).tolist())
print('alpha*59', k2.dual_coef_ * 59, 'fit', k2.predict(X2), k2.predict(X2) * 59, 'f(3)', k2.predict([[3.]]), 'f(1.5)', k2.predict([[1.5]]))
print('f(3)*59', k2.predict([[3.]]) * 59)
c = KernelRidge(alpha=0.5, kernel='rbf', gamma=g).fit(X2, t2 - t2.mean())
print('centred alpha*177', c.dual_coef_ * 177, 'f(3)', t2.mean() + c.predict([[3.]]), 'fit', t2.mean() + c.predict(X2), 'f(10)', t2.mean() + c.predict([[10.]]))
print('residual/lam check', (t2 - k2.predict(X2)) / 0.5, k2.dual_coef_)
print('--- 10.4-3')
d = np.array([[1.], [2], [4]])
for ker, h in [('epanechnikov', 2), ('tophat', 2), ('gaussian', 1)]:
    kd = KernelDensity(kernel=ker, bandwidth=h).fit(d); s = kd.score_samples([[2.5]])[0]
    print(ker, h, 'p(2.5)=%.4f log %.4f' % (np.exp(s), s))
u = np.abs(2.5 - d[:, 0]) / 2; print('epan terms', 1 - u ** 2, (1 - u ** 2).sum() * 3 / 8 / 3)
print('gauss terms', np.exp(-(2.5 - d[:, 0]) ** 2 / 2), np.exp(-(2.5 - d[:, 0]) ** 2 / 2).sum() / 3 / np.sqrt(2 * np.pi))
kd = KernelDensity(bandwidth='scott').fit(d); print('scott on raw', kd.bandwidth_, 3 ** -0.2)
s = d.std(); print('std ddof0', s, 'h data', s * 3 ** -0.2)
z = StandardScaler().fit_transform(d); kz = KernelDensity(bandwidth='scott').fit(z)
pz = np.exp(kz.score_samples((np.array([[2.5]]) - d.mean()) / s))[0]; print('std-space density', pz, 'data density', pz / s)
kd2 = KernelDensity(bandwidth=s * 3 ** -0.2).fit(d); print('direct', np.exp(kd2.score_samples([[2.5]]))[0])
