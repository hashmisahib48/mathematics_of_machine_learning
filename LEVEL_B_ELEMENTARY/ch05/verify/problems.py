"""Numbers and data tables of Problems 5-1 to 5-3 (run from this folder)."""
import sys, os, warnings, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from perceptron import Perceptron as Ours
from bound import radius_margin
from sklearn.datasets import load_wine, load_breast_cancer, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron, SGDClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
warnings.simplefilter('ignore')
D = os.path.join(HERE, '..', 'data')
def wcsv(name, head, rows):
    with open(os.path.join(D, name), 'w', newline='') as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)
def hand(T, s):
    o = Ours().fit(T, s); print('  hand run: mistakes', o.mistakes_, 'w', o.coef_[0], 'b', o.intercept_[0])
    Ta = np.c_[T, np.ones(len(T))]; v = np.r_[o.coef_[0], o.intercept_[0]]; u = v / np.linalg.norm(v)
    ss = np.where(s == np.unique(s)[1], 1, -1); g = (ss * (Ta @ u)).min(); R = np.sqrt((Ta ** 2).sum(1)).max()
    print(f'  final direction: gamma_u {g:.4f}  R {R:.4f}  R^2 {R*R:.4f}  bound {(R/g)**2:.1f}')
    R2, g2, u2 = radius_margin(T, s); print(f'  best: gamma {g2:.4f} bound {(R2/g2)**2:.1f}')
    t = np.zeros(len(T)); w = np.zeros(2); b = 0.
    for ep in range(3):
        for k, (x, si) in enumerate(zip(T, ss)):
            tt = x @ w + b
            if si * tt <= 0: w = w + si * x; b += si; print(f'    ep{ep+1} row{k+1} t={tt:.4f} -> w={np.round(w,2)} b={b}')
print('=== P5-1 wine')
W = load_wine(); nm = list(W.feature_names); m = np.isin(W.target, [0, 2])
X = W.data[m][:, [0, 6]]; y = W.target[m]; sc = StandardScaler().fit(X)
print('n', len(y), np.bincount(y), 'means', sc.mean_, 'sd', sc.scale_)
order = [21, 174, 24, 170, 17, 133]
T = np.round(sc.transform(W.data[order][:, [0, 6]]), 2); s = W.target[order]
wcsv('p5_1_wine_six.csv', ['row', 'cultivar', 'alcohol', 'flavanoids', 'z_alcohol', 'z_flavanoids'],
     [[r + 1, W.target[r], W.data[r, 0], W.data[r, 6], T[k, 0], T[k, 1]] for k, r in enumerate(order)])
for k, r in enumerate(order): print('  row', r + 1, W.target[r], W.data[r, 0], W.data[r, 6], T[k])
hand(T, s)
S = sc.transform(X); o = Ours().fit(S, y); R, g, u = radius_margin(S, y)
print(f'  std all: epochs {o.n_iter_} mistakes {o.mistakes_} w {o.coef_[0]} b {o.intercept_[0]}  R {R:.3f} g {g:.4f} bound {(R/g)**2:.1f}')
o = Ours(max_iter=20000).fit(X, y); R, g, u = radius_margin(X, y)
print(f'  raw all: epochs {o.n_iter_} mistakes {sum(o.mistakes_)}  R {R:.3f} g {g:.4f} bound {(R/g)**2:.0f}')
S3 = StandardScaler().fit_transform(W.data[:, [0, 6]])
for k in range(3):
    o = Ours(max_iter=100).fit(S3, np.where(W.target == k, 1, -1)); print('  cultivar', k, 'vs rest: last epoch mistakes', o.mistakes_[-1])
for est in ['p', 'a']:
    e = Perceptron(random_state=0) if est == 'p' else SGDClassifier(loss='perceptron', penalty=None, learning_rate='constant', eta0=1.0, average=True, random_state=0)
    print('  3 cultivars cv', est, round(cross_val_score(make_pipeline(StandardScaler(), e), W.data[:, [0, 6]], W.target, cv=5).mean(), 4))
print('=== P5-2 cancer')
B = load_breast_cancer(); nm = list(B.feature_names); i, j = nm.index('worst radius'), nm.index('worst concave points')
sc = StandardScaler().fit(B.data); S = sc.transform(B.data); y = B.target
order = [343, 21, 297, 285, 6, 332]; T = np.round(S[order][:, [i, j]], 2); s = y[order]
wcsv('p5_2_tumors_six.csv', ['row', 'class', 'worst_radius', 'worst_concave_points', 'z_radius', 'z_concave'],
     [[r + 1, y[r], B.data[r, i], B.data[r, j], T[k, 0], T[k, 1]] for k, r in enumerate(order)])
for k, r in enumerate(order): print('  row', r + 1, y[r], B.data[r, i], B.data[r, j], T[k])
hand(T, s)
o = Ours(max_iter=100).fit(S[:, [i, j]], y); print('  two features: last 5 epochs', o.mistakes_[-5:], 'acc', round(o.score(S[:, [i, j]], y), 4))
R, g, u = radius_margin(S, y); print(f'  30 std all: R {R:.3f} g {g:.6f} bound {(R/g)**2:,.0f}')
o = Ours(max_iter=20000).fit(S, y); print('  ours 20000 epochs: mistakes', sum(o.mistakes_), 'last epochs', o.mistakes_[-3:], 'train acc', round(o.score(S, y), 4))
for est, e in [('default', Perceptron(random_state=0)), ('tolNone', Perceptron(random_state=0, tol=None, max_iter=1000)),
               ('averaged', SGDClassifier(loss='perceptron', penalty=None, learning_rate='constant', eta0=1.0, average=True, random_state=0))]:
    print('  cv', est, round(cross_val_score(make_pipeline(StandardScaler(), e), B.data, y, cv=5).mean(), 4))
for a in [1e-4, 1e-3, 1e-2]:
    for eta in [1.0, 0.01]:
        e = Perceptron(penalty='l2', alpha=a, eta0=eta, random_state=0)
        print('  l2 alpha', a, 'eta0', eta, round(cross_val_score(make_pipeline(StandardScaler(), e), B.data, y, cv=5).mean(), 4))
print('=== P5-3 digits')
Dg = load_digits(); Xtr, Xte, ytr, yte = train_test_split(Dg.data, Dg.target, test_size=0.25, random_state=0, stratify=Dg.target)
p = Perceptron(random_state=0).fit(Xtr, ytr); print('  n_iter', p.n_iter_, 'train', round(p.score(Xtr, ytr), 4), 'test', round(p.score(Xte, yte), 4))
sc5 = p.decision_function(Xte[5:6])[0]; print('  test digit 6 (index 5) true', yte[5], 'pred', p.predict(Xte[5:6])[0], 'scores', np.round(sc5, 1))
wcsv('p5_3_digit_scores.csv', ['class', 'score'], [[k, round(v, 1)] for k, v in enumerate(sc5)])
print('  |w| per class', np.round(np.linalg.norm(p.coef_, axis=1), 1))
for k in range(10):
    o = Ours(max_iter=200).fit(Xtr, np.where(ytr == k, 1, -1)); print('  digit', k, 'vs rest: epochs', o.n_iter_, 'last mistakes', o.mistakes_[-1])
from sklearn.metrics import confusion_matrix
C = confusion_matrix(yte, p.predict(Xte)); np.fill_diagonal(C, 0); a, b = np.unravel_index(C.argmax(), C.shape); print('  most confused true', a, 'pred', b, C[a, b])
a = SGDClassifier(loss='perceptron', penalty=None, learning_rate='constant', eta0=1.0, average=True, random_state=0).fit(Xtr, ytr); print('  averaged test', round(a.score(Xte, yte), 4))
for rs in range(5): print('  seed', rs, round(Perceptron(random_state=rs).fit(Xtr, ytr).score(Xte, yte), 4))
print('=== extra numbers')
B = load_breast_cancer(); nm = list(B.feature_names); i, j = nm.index('worst radius'), nm.index('worst concave points')
T = np.round(StandardScaler().fit(B.data).transform(B.data)[[343, 21, 297, 285, 6, 332]][:, [i, j]], 2)
w = np.array([-1.39, -1.19]); b = -2.0; print('  P5-2 distances to final line:', np.round(np.abs(T @ w + b) / np.linalg.norm(w), 4))
Dg = load_digits(); Xtr, Xte, ytr, yte = train_test_split(Dg.data, Dg.target, test_size=0.25, random_state=0, stratify=Dg.target)
p = Perceptron(random_state=0).fit(Xtr, ytr); sc5 = p.decision_function(Xte[5:6])[0]; nr = np.linalg.norm(p.coef_, axis=1)
print('  P5-3 distances:', np.round(sc5 / nr, 2), 'argmax', np.argmax(sc5 / nr))
print('  P5-3 standardized pipeline test acc:', round(make_pipeline(StandardScaler(), Perceptron(random_state=0)).fit(Xtr, ytr).score(Xte, yte), 4))
T1 = np.array([[-0.96, 0.36], [-0.14, -1.08], [0.04, 0.53], [-2.24, -1.31], [0.61, 1.22], [-1.37, -0.69]]); s1 = np.array([-1, 1, -1, 1, -1, 1])
print('  P5-1(g) margins after first update:', np.round(s1 * (T1 @ np.array([0.96, -0.36]) - 1), 4), ' |x~_1|^2 =', round((T1[0] ** 2).sum() + 1, 4))
print('  P5-3(h) stored numbers:', 10 * 64 + 10, 'vs', 1347 * 64)
