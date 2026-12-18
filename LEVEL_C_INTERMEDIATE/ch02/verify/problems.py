"""Data tables and every checkable part of Problems 2-1 to 2-3 (Chapter 2, Level C)."""
import numpy as np, os, warnings
from sklearn.datasets import load_digits, load_iris, load_diabetes
from sklearn.metrics.pairwise import rbf_kernel, sigmoid_kernel
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
np.set_printoptions(precision=4, suppress=True)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
print('==== P2-1 digits')
D = load_digits(); X = D.images[0]; print('target', D.target[0]); print(X.astype(int))
U, d, Vt = np.linalg.svd(X); print('d', d.round(3), 'sum d2', (d ** 2).sum(), 'sum x2', (X ** 2).sum(), 'rank', np.linalg.matrix_rank(X))
print('zero columns', np.where(X.sum(0) == 0)[0], 'zero rows', np.where(X.sum(1) == 0)[0])
tot = (d ** 2).sum()
for k in range(1, 6):
    Xk = U[:, :k] * d[:k] @ Vt[:k]; e = ((X - Xk) ** 2).sum()
    print('k', k, 'tail', round((d[k:] ** 2).sum(), 3), 'err', round(e, 3), 'rel', round(e / tot, 4), 'kept', round(1 - e / tot, 4), 'spec', round(np.linalg.norm(X - Xk, 2), 3), 'storage', k * 17)
cs = (X ** 2).sum(0); top = np.argsort(cs)[::-1][:2]; print('column sums of squares', cs, 'top2 cols', top, 'err keep 2 cols', tot - cs[top].sum())
np.savetxt(os.path.join(DATA, 'p2_1_digit0_singular_values.csv'), np.c_[np.arange(1, 9), d.round(3)], fmt=['%d', '%.3f'], delimiter=',', header='j,d_j', comments='')
Z = D.data - D.data.mean(0); s = np.linalg.svd(Z, compute_uv=False); c = np.cumsum(s ** 2) / (s ** 2).sum()
k90 = np.argmax(c >= 0.9) + 1; print('all digits: d1..5', s[:5].round(2), 'k for 90%', k90, 'share', c[k90 - 1].round(4), 'share k-1', c[k90 - 2].round(4))
print('PCA ratio check', np.allclose(PCA().fit(D.data).explained_variance_ratio_, s ** 2 / (s ** 2).sum()), 'lambda1', (s[0] ** 2 / (len(Z) - 1)).round(3), PCA().fit(D.data).explained_variance_[0].round(3))
zeros = D.images[D.target == 0]; sh = []
for im in zeros:
    dd = np.linalg.svd(im, compute_uv=False); sh.append((dd[:2] ** 2).sum() / (dd ** 2).sum())
print('zeros: n', len(zeros), 'mean share rank 2', np.mean(sh).round(4), 'min', np.min(sh).round(4))
print('==== P2-2 iris')
I = load_iris(); P = I.data[:, 2:]; ids = [24, 98, 50, 100]; F = P[ids]; print('flowers', ids, I.target[ids], F)
np.savetxt(os.path.join(DATA, 'p2_2_iris_four_flowers.csv'), np.c_[ids, I.target[ids], F], fmt=['%d', '%d', '%.1f', '%.1f'], delimiter=',', header='index,species,petal_length_cm,petal_width_cm', comments='')
G = F @ F.T; print('linear Gram', G); sq = ((F[:, None] - F[None]) ** 2).sum(2); print('sq dist', sq)
K = rbf_kernel(F, gamma=0.5); print('RBF 0.5', K.round(4), 'eig', np.linalg.eigvalsh(K).round(4))
print('feature dist^2 24-100', 2 - 2 * K[0, 3], 'input', sq[0, 3])
xm, xp = P[24], P[98]; df = xp - xm; al = 2 / (df @ df); w = al * df; b = 1 - w @ xp
print('hard margin: diff', df, '|diff|^2', df @ df, 'alpha', round(al, 4), 'w', w.round(4), 'b', round(b, 4), 'check', w @ xp + b, w @ xm + b, 'width', 2 / np.linalg.norm(w), np.linalg.norm(df))
svc = SVC(kernel='linear', C=1e6).fit(np.array([xm, xp]), [-1, 1]); print('SVC', svc.dual_coef_, svc.coef_, svc.intercept_)
mid = (xm + xp) / 2; print('midpoint', mid, 'f(mid)', w @ mid + b)
for g in [0.1, 1, 10]:
    ev = np.linalg.eigvalsh(rbf_kernel(P, gamma=g)); print('gamma', g, 'min eig', ev.min(), 'n > 1e-10*max', (ev > 1e-10 * ev.max()).sum(), 'n<1e-10', (ev < 1e-10 * ev.max()).sum(), 'max', ev.max().round(3), 'trace', ev.sum().round(3))
print('distinct petal rows', len(np.unique(P, axis=0)))
S = sigmoid_kernel(I.data); ev = np.linalg.eigvalsh(S); print('sigmoid default: gamma', 1 / 4, 'neg eigs', (ev < -1e-8).sum(), 'min', ev.min().round(3), 'max', ev.max().round(3))
Xs = (I.data - I.data.mean(0)) / I.data.std(0); ev = np.linalg.eigvalsh(sigmoid_kernel(Xs)); print('sigmoid std: neg', (ev < -1e-8).sum(), 'min', ev.min().round(3))
print('==== P2-3 diabetes')
Db = load_diabetes(scaled=False); y = Db.target; n = len(y); bmi = Db.data[:, 2]
print('n', n, 'mean', y.mean().round(2), 'mean ln', np.log(y).mean().round(4), 'geo', np.exp(np.log(y).mean()).round(2), 'ln mean', np.log(y.mean()).round(4), 'median', np.median(y), 'sd_n', y.std().round(3), 'se', (y.std() / np.sqrt(n)).round(3))
print('P(out)', round((1 - 1 / n) ** n, 4), 'distinct', round(n * (1 - (1 - 1 / n) ** n), 1), 'oob', round(n * (1 - 1 / n) ** n, 1))
rng = np.random.default_rng(0); idx = rng.integers(0, n, (2000, n)); bm = y[idx].mean(1); bmed = np.median(y[idx], 1)
print('boot SE mean', bm.std(ddof=1).round(3), 'median', bmed.std(ddof=1).round(3))
# sigma^2 and rho of bootstrapped trees at patient 0, over fresh training sets of 200 patients drawn from the others
rng = np.random.default_rng(1); x0 = Db.data[:1]; others = np.arange(1, n); R = 2000; pairs = []; bag10 = []
for rep in range(R):
    tr = rng.choice(others, 200, replace=False); preds = []
    for b in range(10):
        bi = tr[rng.integers(0, 200, 200)]
        t = DecisionTreeRegressor(random_state=int(rng.integers(1e9))).fit(Db.data[bi], y[bi]); preds.append(t.predict(x0)[0])
    pairs.append(preds); bag10.append(np.mean(preds))
pairs = np.array(pairs); s2 = pairs.var(0, ddof=1).mean(); C = np.corrcoef(pairs.T); rho = C[np.triu_indices(10, 1)].mean()
print('sigma2', s2.round(1), 'sigma', np.sqrt(s2).round(2), 'rho', rho.round(3), 'Var bag10 sim', np.var(bag10, ddof=1).round(1), 'formula', (rho * s2 + (1 - rho) * s2 / 10).round(1))
for B in [1, 10, 100]: print('B', B, (rho * s2 + (1 - rho) * s2 / B).round(1))
print('floor', (rho * s2).round(1))
gb = GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=1).fit(bmi[:, None], y)
tr = gb.estimators_[0, 0].tree_; print('stump threshold', tr.threshold[0], 'leaf values', tr.value[1:, 0, 0], 'F0', gb.init_.constant_.ravel(), 'n left/right', tr.n_node_samples[1:])
left = bmi <= tr.threshold[0]; print('check leaf means', (y[left] - y.mean()).mean(), (y[~left] - y.mean()).mean(), 'counts', left.sum(), (~left).sum())
print('F1(bmi=30)', gb.predict([[30.0]]), 'F1(bmi=25)', gb.predict([[25.0]]))
for nu in [1.0, 0.1]:
    g = GradientBoostingRegressor(n_estimators=200, learning_rate=nu, max_depth=1).fit(bmi[:, None], y)
    mse = [((y - p) ** 2).mean() for p in g.staged_predict(bmi[:, None])]
    print('nu', nu, 'train MSE M=1,2,10,200', [round(mse[i], 1) for i in [0, 1, 9, 199]])
print('MSE of mean', y.var().round(1))
rows = [('mean_y', 152.13), ('median_y', 140.5), ('sd_y_divisor_n', 77.006), ('mean_ln_y', 4.8813), ('tree_sigma2_patient0', 5330), ('tree_rho_patient0', 0.068),
        ('stump_threshold_bmi', 27.25), ('leaf_left_277', -31.357), ('leaf_right_165', 52.642)]
with open(os.path.join(DATA, 'p2_3_diabetes_summary.csv'), 'w') as f:
    f.write('quantity,value\n'); [f.write(f'{k},{v}\n') for k, v in rows]
print('written', len(rows))
print('==== P2-3 (g) absolute loss')
g1 = GradientBoostingRegressor(loss='absolute_error', n_estimators=1, learning_rate=1.0, max_depth=1).fit(bmi[:, None], y)
t1 = g1.estimators_[0, 0].tree_; F0 = np.median(y)
print('init', g1.init_.constant_.ravel() if hasattr(g1.init_, 'constant_') else g1.init_, 'median', F0)
print('threshold', t1.threshold[0], 'leaf values', t1.value[1:, 0, 0], 'n', t1.n_node_samples[1:])
L = bmi <= t1.threshold[0]; r = y - F0
print('median residual left/right', np.median(r[L]), np.median(r[~L]), 'mean sign left/right', np.sign(r[L]).mean().round(4), np.sign(r[~L]).mean().round(4))
print('train MAE F0', np.abs(r).mean().round(2), 'F1', np.abs(y - g1.predict(bmi[:, None])).mean().round(2))
print('==== P2-2 (e) all setosa and versicolor')
m = I.target < 2; Xs, ys = P[m], np.where(I.target[m] == 0, -1, 1)
sv = SVC(kernel='linear', C=1e6).fit(Xs, ys)
print('support', sv.support_, Xs[sv.support_], 'dual', sv.dual_coef_.round(4), 'sum', sv.dual_coef_.sum().round(10))
marg = ys * sv.decision_function(Xs); print('margins of SVs', (ys[sv.support_] * sv.decision_function(Xs[sv.support_])).round(4), 'min margin all', marg.min().round(4), 'w', sv.coef_.round(4), 'b', sv.intercept_.round(4), 'width', (2 / np.linalg.norm(sv.coef_)).round(4))
