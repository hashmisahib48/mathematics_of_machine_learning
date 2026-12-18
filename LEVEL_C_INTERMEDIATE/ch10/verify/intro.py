import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KernelDensity
x = np.array([1, 2, 4, 5, 7.]); y = np.array([2.0, 3.0, 1.0, 1.5, 3.5])
for g, lam in [(0.5, 0.1), (0.5, 0.5), (1, 0.1)]:
    m = KernelRidge(alpha=lam, kernel='rbf', gamma=g).fit(x[:, None], y)
    print(g, lam, np.round(m.dual_coef_, 3), 'fit', np.round(m.predict(x[:, None]), 3), 'at 3,10', np.round(m.predict([[3], [10]]), 3))
r = Ridge(alpha=0.1).fit(x[:, None], y); print('ridge', r.coef_, r.intercept_, 'R2', r.score(x[:, None], y))
kd = KernelDensity(bandwidth=1.0).fit(x[:, None]); print('kde at 1..7', np.round(np.exp(kd.score_samples(np.arange(0, 9.)[:, None])), 4))
