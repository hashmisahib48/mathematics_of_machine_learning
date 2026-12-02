"""Values quoted in the problems of Chapter 2 and reference results (not printed in the book)."""
import os
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import logsumexp
from sklearn.datasets import load_diabetes, load_digits, load_wine, load_breast_cancer
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
np.set_printoptions(precision=4, suppress=True)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
print('=== P2-1 diabetes, orthonormal features and soft thresholding')
D = load_diabetes(); X = D.data; y = D.target - D.target.mean(); n = len(y)
Xc = X - X.mean(0); Q, R = np.linalg.qr(Xc)         # orthonormal columns spanning the centered features
z = Q.T @ y; print('n', n, 'z = Q^T y', z.round(2))
print('||y||', np.linalg.norm(y).round(2), 'L1 z', np.abs(z).sum().round(2), 'L2 z', np.linalg.norm(z).round(2), 'max', np.abs(z).max().round(2))
for lam in [50, 150]:
    s = np.sign(z) * np.maximum(np.abs(z) - lam, 0)
    las = Lasso(alpha=lam / n, fit_intercept=False, tol=1e-12, max_iter=100000).fit(Q, y)
    print('lam', lam, 'soft', s.round(2), 'nonzero', (s != 0).sum(), 'lasso agrees', np.allclose(las.coef_, s, atol=1e-6))
    print('   L1 of soft', np.abs(s).sum().round(2), 'RSS', ((y - Q @ s)**2).sum().round(0))
print('ols RSS', ((y - Q @ z)**2).sum().round(0), 'TSS', (y**2).sum().round(0))
print('lam to keep only 1:', np.sort(np.abs(z))[-2].round(2), 'all zero above', np.abs(z).max().round(2))
pd.DataFrame({'component': np.arange(1, 11), 'z': z.round(2)}).to_csv(os.path.join(DATA, 'p2_1_diabetes_z.csv'), index=False)
print('ridge z/(1+lam) lam=1', (z / 2).round(2)[:3])

print('=== P2-3 digits, Laplace smoothing and log-sum-exp')
G = load_digits(); X, t = G.data, G.target
print('shape', X.shape, 'class sizes', np.bincount(t), 'max value', X.max())
c0 = X[t == 0].sum(0); c1 = X[t == 1].sum(0); print('class totals', c0.sum(), c1.sum())
zero0 = np.where(c0 == 0)[0]; zero1 = np.where(c1 == 0)[0]; print('zero pixels class0', len(zero0), 'class1', len(zero1))
print('pixels zero in class 0 but not in 1:', [int(j) for j in zero0 if c1[j] > 0])
th = lambda c, a: (c + a) / (c.sum() + 64 * a)
P5 = [3, 20, 24, 36, 44]
for j in P5:
    print(' pixel', j, 'count0', c0[j], 'count1', c1[j], 'theta0 a=0', th(c0, 0)[j].round(6), 'a=1', th(c0, 1)[j].round(6),
          'theta1 a=0', th(c1, 0)[j].round(6), 'a=1', th(c1, 1)[j].round(6))
tab = pd.DataFrame({'pixel': P5, 'count_0': c0[P5].astype(int), 'count_1': c1[P5].astype(int)})
print(tab); tab.to_csv(os.path.join(DATA, 'p2_3_digits_counts.csv'), index=False)
full = MultinomialNB(alpha=1.0).fit(X, t)
print('theta matches feature_log_prob_', np.allclose(np.exp(full.feature_log_prob_[0]), th(c0, 1)), np.allclose(np.exp(full.feature_log_prob_[1]), th(c1, 1)))
ones = X[t == 1]; print('images of 1 with ink in pixel 24', int((ones[:, 24] > 0).sum()), 'of', len(ones))
Xtr, Xte, ytr, yte = train_test_split(X, t, test_size=0.25, random_state=0, stratify=t)
print('train/test', len(ytr), len(yte))
for a in [1e-10, 0.01, 0.1, 1.0, 10.0, 100.0]:
    nb = MultinomialNB(alpha=a).fit(Xtr, ytr); print('alpha', a, 'acc', round(nb.score(Xte, yte), 4))
nb = MultinomialNB(alpha=1.0).fit(Xtr, ytr); jl = nb.predict_joint_log_proba(Xte[:1])
print('joint log', jl.round(1), 'max', jl.max().round(2), 'LSE', logsumexp(jl).round(2), 'naive exp', np.exp(jl).sum())
print('post', np.exp(jl - logsumexp(jl)).round(4), nb.predict_proba(Xte[:1]).round(4), 'pred', nb.predict(Xte[:1]), 'true', yte[0])

print('=== P2-2 wine, covariance and eigenvectors')
W = load_wine(); X, t = W.data, W.target; print(W.feature_names[5], W.feature_names[6], X.shape, np.bincount(t))
a, b = X[:, 5], X[:, 6]; r = np.corrcoef(a, b)[0, 1]
print('means', a.mean().round(3), b.mean().round(3), 'sd', a.std(ddof=1).round(3), b.std(ddof=1).round(3), 'r', r.round(4))
S2 = np.cov(np.c_[a, b].T); print('S2', S2.round(4), 'eig', np.linalg.eigvalsh(S2).round(4))
Z = (np.c_[a, b] - np.c_[a, b].mean(0)) / np.c_[a, b].std(0, ddof=1); print('corr eig', np.linalg.eigvalsh(np.cov(Z.T)).round(4), '1-r 1+r', (1 - r).round(4), (1 + r).round(4))
tab = []
for k in range(3):
    s = t == k; tab.append([k, s.sum(), a[s].mean().round(2), a[s].std(ddof=1).round(2), b[s].mean().round(2), b[s].std(ddof=1).round(2), np.corrcoef(a[s], b[s])[0, 1].round(3)])
tab = pd.DataFrame(tab, columns=['class', 'n', 'phenols_mean', 'phenols_sd', 'flav_mean', 'flav_sd', 'r']); print(tab)
tab.to_csv(os.path.join(DATA, 'p2_2_wine_classes.csv'), index=False)
Zall = (X - X.mean(0)) / X.std(0, ddof=1); lam, V = np.linalg.eigh(np.cov(Zall.T)); lam = lam[::-1]
print('13 eig', lam.round(3), 'frac top2', (lam[:2].sum() / lam.sum()).round(4), 'sum', lam.sum().round(3))
mu = [X[t == k][:, [5, 6]].mean(0) for k in range(3)]; Sg = [np.cov(X[t == k][:, [5, 6]].T) for k in range(3)]; pri = np.bincount(t) / len(t)
L = np.array([[stats.multivariate_normal(mu[k], Sg[k]).logpdf(x) + np.log(pri[k]) for k in range(3)] for x in X[:, [5, 6]]])
print('Gaussian class rule acc (train)', (L.argmax(1) == t).mean().round(4))
x0 = X[0, [5, 6]]; print('wine 0', x0, 'class', t[0])
for k in range(3):
    d = x0 - mu[k]; print(' class', k, 'eucl', np.linalg.norm(d).round(3), 'maha', np.sqrt(d @ np.linalg.inv(Sg[k]) @ d).round(3))

