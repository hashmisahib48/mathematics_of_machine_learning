"""Data tables of the three problems (written to ../data) and a check of every part."""
import numpy as np, csv, os, warnings
from sklearn.datasets import load_wine, load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, AdaBoostRegressor
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
def wcsv(name, head, rows):
    with open(os.path.join(D, name), 'w', newline='') as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)
# ------------------------------------------------------------- P1-1
W = load_wine(); X, y = W.data, W.target; nm = list(W.feature_names)
i, j = nm.index('total_phenols'), nm.index('flavanoids'); A = X[:, [i, j]]
mu, sd = A.mean(0), A.std(0); Z = (A - mu) / sd; r = np.corrcoef(Z.T)[0, 1]
print('P1-1 mean', mu.round(3), 'sd', sd.round(3), 'r', round(r, 3))
rows = [0, 59, 70, 100, 130]
wcsv('p1_1_wine_phenols.csv', ['wine', 'cultivar', 'total_phenols', 'flavanoids'], [[k, y[k], A[k, 0], A[k, 1]] for k in rows])
v1, v2 = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
zr = (A[rows] - mu.round(3)) / sd.round(3)
print('P1-1 z (rounded table values)', zr.round(2).tolist())
print('P1-1 scores v1', (zr @ v1).round(2), 'v2', (zr @ v2).round(2))
R = np.array([[1, r], [r, 1]])
print('P1-1 var along e1, v1, v2', [round(float(v @ R @ v), 3) for v in [np.array([1, 0]), v1, v2]], 'share', round((1 + r) / 2, 3))
p = PCA(2).fit(Z); print('P1-1 PCA ev', p.explained_variance_.round(4), 'expected', round((1 + r) * 178 / 177, 4), round((1 - r) * 178 / 177, 4), 'comp', p.components_.round(4).tolist())
S = StandardScaler().fit_transform(X); c = np.cumsum(PCA().fit(S).explained_variance_ratio_)
print('P1-1 cumulative', c.round(3).tolist(), 'k for 80%', int(np.argmax(c >= 0.8)) + 1)
T = p.transform(Z)
for name, lab in [('kmeans', KMeans(3, n_init=10, random_state=0).fit_predict(T)), ('gmm', GaussianMixture(3, random_state=0).fit_predict(T)),
                  ('kmeans PC1 only', KMeans(3, n_init=10, random_state=0).fit_predict(T[:, :1]))]:
    print('P1-1 ARI', name, round(ari(y, lab), 3))
# ------------------------------------------------------------- P1-2
B = load_breast_cancer(); bn = list(B.feature_names); cols = [bn.index('mean concave points'), bn.index('mean texture')]
Zb = StandardScaler().fit_transform(B.data[:, cols]); t = np.where(B.target == 1, 1, -1)
print('P1-2 n', len(t), 'benign', (t == 1).sum(), 'raw mean', B.data[:, cols].mean(0).round(4), 'sd', B.data[:, cols].std(0).round(4))
models = [Perceptron(random_state=0), LogisticRegression(), SVC(kernel='linear', C=1)]
L = []
for m in models:
    m.fit(Zb, t); w = m.coef_[0]; b = m.intercept_[0]; f = Zb @ w + b; g = t * f / np.linalg.norm(w); L.append((w, b))
    print('P1-2', type(m).__name__, 'w', w.round(3), 'b', round(b, 3), '|w|', round(np.linalg.norm(w), 3), 'acc', round((np.sign(f) == t).mean(), 3),
          'min margin', round(g.min(), 3), 'negative', int((g < 0).sum()), 'df==f', np.allclose(m.decision_function(Zb), f))
    if hasattr(m, 'n_support_'): print('P1-2 support vectors', m.n_support_.sum(), 'within 1/|w| or wrong', int((t * f < 1 + 1e-9).sum()), 'strictly', int((t*f < 1 - 1e-6).sum()))
    if hasattr(m, 'predict_proba'):
        try: print('P1-2 proba check', np.allclose(m.predict_proba(Zb)[:, 1], 1 / (1 + np.exp(-f))))
        except Exception as e: print(e)
tum = [0, 19, 76, 215, 414, 455]
for k in tum: print('P1-2 tumor', k, Zb[k].round(2), t[k], 'f_svm', round(float(Zb[k].round(2) @ L[2][0].round(3) + round(L[2][1], 3)), 3), [round(float(t[k] * (Zb[k].round(2) @ w.round(3) + round(b, 3)) / np.linalg.norm(w.round(3))), 2) for w, b in L])
wcsv('p1_2_tumor_lines.csv', ['row', 'z_concave_points', 'z_texture', 'y'], [[k, round(Zb[k, 0], 2), round(Zb[k, 1], 2), t[k]] for k in tum])
wcsv('p1_2_lines.csv', ['estimator', 'w1', 'w2', 'b'], [[type(m).__name__, round(w[0], 3), round(w[1], 3), round(b, 3)] for m, (w, b) in zip(models, L)])
for m in [LogisticRegression(), SVC(kernel='linear'), SVC()]:
    print('P1-2 CV', type(m).__name__, getattr(m, 'kernel', ''), round(cross_val_score(make_pipeline(StandardScaler(), m), B.data[:, cols], t).mean(), 3))
# ------------------------------------------------------------- P1-3
Dd = load_diabetes(); Xd, yd = Dd.data, Dd.target
X_tr, X_te, y_tr, y_te = train_test_split(Xd, yd, test_size=0.25, random_state=0)
bag = BaggingRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=5, random_state=0).fit(X_tr, y_tr)
P5 = np.array([e.predict(X_te[:, f]) for e, f in zip(bag.estimators_, bag.estimators_features_)])
print('P1-3 bag.predict == mean of trees', np.allclose(bag.predict(X_te), P5.mean(0)))
pts = [0, 1, 2, 3]
tab = [[k, round(y_te[k], 1)] + [round(v, 1) for v in P5[:, k]] for k in pts]
wcsv('p1_3_diabetes_trees.csv', ['test_patient', 'y', 'tree1', 'tree2', 'tree3', 'tree4', 'tree5'], tab)
for row in tab: print('P1-3 row', row, 'mean', round(np.mean(row[2:]), 2))
Tt = np.array([r_[2:] for r_ in tab]); yy = np.array([r_[1] for r_ in tab])
print('P1-3 bagged MSE (4)', round(((Tt.mean(1) - yy) ** 2).mean(), 1), 'tree MSEs', ((Tt - yy[:, None]) ** 2).mean(0).round(1), 'mean tree MSE', round(((Tt - yy[:, None]) ** 2).mean(), 1))
print('P1-3 test R2 5 trees', round(bag.score(X_te, y_te), 3), 'single trees', [round(1 - ((P5[k] - y_te) ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum(), 3) for k in range(5)])
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for B_ in [10, 50, 200]:
        bg = BaggingRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=B_, oob_score=True, random_state=0).fit(X_tr, y_tr)
        print('P1-3 B', B_, 'test R2', round(bg.score(X_te, y_te), 3), 'oob', round(bg.oob_score_, 3))
rf = RandomForestRegressor(max_features=0.33, random_state=0).fit(X_tr, y_tr); print('P1-3 RF test R2', round(rf.score(X_te, y_te), 3))
ad = AdaBoostRegressor(random_state=0).fit(X_tr, y_tr); st = [1 - ((p_ - y_te) ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum() for p_ in ad.staged_predict(X_te)]
print('P1-3 Ada rounds', len(st), 'R2 at 1,10,50', [round(st[k], 3) for k in (0, 9, len(st) - 1)])
print('P1-3 n', len(yd), 'train', len(y_tr), 'test', len(y_te), 'y range', yd.min(), yd.max())
# P1-3 (e) deep trees
for d in [3, None]:
    one = DecisionTreeRegressor(max_depth=d, random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
    bg = BaggingRegressor(DecisionTreeRegressor(max_depth=d), n_estimators=200, random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
    print('P1-3e depth', d, 'one tree R2', round(one, 3), '200 bagged R2', round(bg, 3))
