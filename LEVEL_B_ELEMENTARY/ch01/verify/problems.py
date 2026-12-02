"""Numbers and data tables of Problems 1-1 to 1-3 and of the slate in 1.3."""
import os, numpy as np
from sklearn.datasets import load_wine, load_diabetes, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
# ---- slate: combining two batch means
b1, b2 = np.array([2., 4.]), np.array([6., 8., 10.])
print('slate means', b1.mean(), b2.mean(), (2 * b1.mean() + 3 * b2.mean()) / 5, np.r_[b1, b2].mean())
# ---- Problem 1-1: class means of color intensity and proline, wine 100
W = load_wine(); X, y = W.data, W.target; nm = W.feature_names
J = [nm.index('color_intensity'), nm.index('proline')]; Z = X[:, J]
M = np.array([Z[y == k].mean(0) for k in range(3)]); s = Z.std(0); n = np.bincount(y)
print('P1-1 counts', n, 'means', M.round(2).tolist(), 'sd (ddof=0)', s.round(3), 'wine 100', Z[100], 'class', y[100])
Mr = M.round(2); sr = np.array([round(s[0], 2), round(s[1], 1)])
d_raw = np.sqrt(((Z[100] - Mr) ** 2).sum(1)); d_std = np.sqrt((((Z[100] - Mr) / sr) ** 2).sum(1))
print('P1-1 raw distances', d_raw.round(1), 'scaled', d_std.round(3))
with open(os.path.join(DATA, 'p1_1_wine_centers.csv'), 'w') as f:
    f.write('cultivar,wines,color_intensity_mean,proline_mean\n')
    for k in range(3): f.write(f'{k},{n[k]},{M[k,0]:.2f},{M[k,1]:.2f}\n')
    f.write(f'wine 100,1,{Z[100,0]:.2f},{Z[100,1]:.2f}\n'); f.write(f'standard deviation,178,{s[0]:.3f},{s[1]:.3f}\n')
# ---- Problem 1-2: least-squares weights of the standardized diabetes features
D = load_diabetes(); S = StandardScaler().fit_transform(D.data)
lr = LinearRegression().fit(S, D.target); w = lr.coef_
print('P1-2 weights', [f'{a} {b:.1f}' for a, b in zip(D.feature_names, w)], 'intercept', round(lr.intercept_, 1))
wr = w.round(1); print('P1-2 L1', round(abs(wr).sum(), 1), 'L2sq', round((wr ** 2).sum(), 2))
print('P1-2 corr s1,s2', np.corrcoef(D.data[:, 4], D.data[:, 5])[0, 1].round(3))
with open(os.path.join(DATA, 'p1_2_diabetes_weights.csv'), 'w') as f:
    f.write('feature,weight\n'); [f.write(f'{a},{b:.1f}\n') for a, b in zip(D.feature_names, w)]
# ---- Problem 1-3: two batches of malignant tumors, mean radius
B = load_breast_cancer(); r = B.data[:, list(B.feature_names).index('mean radius')]; t = B.target
mal = np.where(t == 0)[0]; h1, h2 = mal[mal < 285], mal[mal >= 285]
st = [(len(h), r[h].mean(), r[h].var()) for h in (h1, h2)]
for k, (nn, m, v) in enumerate(st): print(f'P1-3 batch {k+1}: n={nn} mean={m:.3f} var={v:.3f}')
(n1, m1, v1), (n2, m2, v2) = [(a, round(b, 3), round(c, 3)) for a, b, c in st]; N = n1 + n2
mc = (n1 * m1 + n2 * m2) / N; vc = (n1 * v1 + n2 * v2) / N + n1 * n2 * (m1 - m2) ** 2 / N ** 2
print(f'P1-3 combined from table: mean={mc:.3f} var={vc:.3f}; all malignant: mean={r[mal].mean():.3f} var={r[mal].var():.3f} n={len(mal)}')
with open(os.path.join(DATA, 'p1_3_tumor_batches.csv'), 'w') as f:
    f.write('batch,rows,malignant_tumors,mean_radius_mean,mean_radius_variance\n')
    f.write(f'1,0-284,{n1},{m1:.3f},{v1:.3f}\n2,285-568,{n2},{m2:.3f},{v2:.3f}\n')
# GaussianNB fed the two halves with partial_fit: malignant class, mean radius (var_ includes epsilon_)
from sklearn.naive_bayes import GaussianNB
nb = GaussianNB(); nb.partial_fit(B.data[:285], t[:285], classes=[0, 1]); nb.partial_fit(B.data[285:], t[285:])
print('P1-3 GaussianNB partial_fit theta, var, epsilon', nb.theta_[0, 0].round(4), nb.var_[0, 0].round(4), nb.epsilon_)
