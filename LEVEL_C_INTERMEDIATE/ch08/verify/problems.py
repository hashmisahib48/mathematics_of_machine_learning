import sys, numpy as np, pandas as pd, warnings
warnings.simplefilter('ignore'); sys.path.insert(0, '../code')
from sklearn import svm
from sklearn.linear_model import SGDClassifier, Perceptron
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.preprocessing import StandardScaler
from svmqp import SVC
from dcd import LinearSVC
print('===== 8-1')
bc = load_breast_cancer(); f = ['worst radius', 'worst concave points']; j = [list(bc.feature_names).index(c) for c in f]
Z = StandardScaler().fit_transform(bc.data[:, j]); y = np.where(bc.target == 1, 1, -1); n = len(y)
s = svm.SVC(kernel='linear', C=1).fit(Z, y); w, b = s.coef_[0], s.intercept_[0]; a = np.zeros(n); a[s.support_] = np.abs(s.dual_coef_[0])
print('w', w.round(3), 'b', round(b, 3), 'nSV', len(s.support_), 'bounded', np.sum(a > 1 - 1e-6), 'errors', np.sum((Z @ w + b) * y < 0))
rows = [0, 3, 207, 448, 5, 19, 13, 38]
T = pd.DataFrame({'tumor': rows, 'radius': Z[rows, 0].round(2), 'concave': Z[rows, 1].round(2), 'diagnosis': ['benign' if y[i] > 0 else 'malignant' for i in rows]})
T.to_csv('../data/p8_1_tumors.csv', index=False); print(T)
wr, br = w.round(3), round(b, 3); fr = T.radius * wr[0] + T.concave * wr[1] + br; mr = fr * y[rows]
print('hand f', fr.round(3).tolist(), 'm', mr.round(3).tolist(), 'xi', np.maximum(0, 1 - mr).round(3).tolist(), 'alpha', a[rows].round(4).tolist())
print('width', round(2 / np.linalg.norm(wr), 4), 'sum xi 8', np.maximum(0, 1 - mr).sum().round(3))
o = SVC(C=1).fit(Z, y); print('own dw', abs(o.coef_ - s.coef_).max(), 'db', abs(o.intercept_ - s.intercept_).max(), 'own nSV', len(o.support_))
for C in [0.01, 0.1, 1, 10, 100]:
    for nm, X in [('2f', Z), ('30f', StandardScaler().fit_transform(bc.data))]:
        t = svm.SVC(kernel='linear', C=C).fit(X, y); print(nm, C, len(t.support_), np.sum(t.predict(X) != y), round(2 / np.linalg.norm(t.coef_), 3))
g = SGDClassifier(loss='hinge', alpha=1 / n, tol=None, max_iter=1000, average=True, random_state=0).fit(Z, y)
obj = lambda w, b: 0.5 * w @ w + np.maximum(0, 1 - y * (Z @ w + b)).sum()
print('sgd', g.coef_.round(3), g.intercept_.round(3), 'obj', obj(g.coef_[0], g.intercept_[0]).round(3), 'svc obj', obj(w, b).round(3))
print('===== 8-2')
ir = load_iris(); P = ir.data[:, 2:]; t = np.where(ir.target == 0, 1, -1)
h = svm.SVC(kernel='linear', C=1e6).fit(P, t); print('hard w', h.coef_, 'b', h.intercept_, 'SV', h.support_, h.dual_coef_)
rows = [0, 44, 50, 98, 100]
T = pd.DataFrame({'flower': rows, 'species': [ir.target_names[ir.target[i]] for i in rows], 'petal_length': P[rows, 0], 'petal_width': P[rows, 1]})
T.to_csv('../data/p8_2_iris.csv', index=False); print(T)
d = P[44] - P[98]; al = 2 / (d @ d); w = al * d; b = 1 - w @ P[44]; print('hand alpha', al, 'w', w, 'b', b, 'b check', -1 - w @ P[98], 'width', 2 / np.linalg.norm(w), 'sum a', 2 * al, '||w||^2', w @ w)
print('margins table', ((P[rows] @ w + b) * t[rows]).round(3), 'min all', ((P @ w + b) * t).min())
o = SVC(C=1e6).fit(P, t); print('own', o.coef_, o.intercept_, o.support_)
for sc in [1, 10, 100]:
    l = svm.LinearSVC(loss='hinge', C=100, intercept_scaling=sc, max_iter=1000000, tol=1e-8).fit(P, t); print('LinearSVC hinge C=100 s', sc, l.coef_.round(4), l.intercept_.round(4), 'min m', ((l.decision_function(P)) * t).min().round(4))
for seed in range(3):
    p = Perceptron(random_state=seed).fit(P, t); m = p.decision_function(P) * t; print('perceptron', seed, p.coef_.round(3), p.intercept_, 'gamma', (m.min() / np.linalg.norm(p.coef_)).round(4))
print('half-width', 1 / np.linalg.norm(h.coef_))
print('===== 8-3')
wi = load_wine(); k = wi.target < 2; Xw = wi.data[k][:, [0, 12]]; Zw = StandardScaler().fit_transform(Xw); yw = np.where(wi.target[k] == 0, 1, -1)
rows = [0, 60, 5, 100]
T = pd.DataFrame({'wine': rows, 'cultivar': [wi.target[i] for i in rows], 'alcohol': Xw[rows, 0], 'proline': Xw[rows, 1], 'z_alcohol': Zw[rows, 0].round(2), 'z_proline': Zw[rows, 1].round(2)})
T.to_csv('../data/p8_3_wines.csv', index=False); print(T)
X4 = np.c_[T.z_alcohol, T.z_proline]; y4 = yw[rows]; Xt = np.c_[X4, np.ones(4)]; al = np.zeros(4); wt = np.zeros(3)
for i in range(4):
    G = y4[i] * wt @ Xt[i] - 1; new = min(max(al[i] - G / (Xt[i] @ Xt[i]), 0), 1); wt += (new - al[i]) * y4[i] * Xt[i]; al[i] = new
    print('step', i + 1, 'Q', round(Xt[i] @ Xt[i], 4), 'G', round(G, 4), 'alpha', round(new, 4), 'w~', wt.round(4))
o = LinearSVC(C=1, tol=1e-12, max_iter=100000).fit(X4, y4); l = svm.LinearSVC(loss='hinge', C=1, tol=1e-10, max_iter=100000).fit(X4, y4)
print('4 wines own', o.coef_.round(4), o.intercept_.round(4), o.alpha_.round(4), 'sk', l.coef_.round(4), l.intercept_.round(4), 'm', (o.decision_function(X4) * y4).round(4))
for sc in [1, 10, 100]:
    o = LinearSVC(C=1, intercept_scaling=sc, tol=1e-10, max_iter=100000).fit(Zw, yw); l = svm.LinearSVC(loss='hinge', C=1, intercept_scaling=sc, tol=1e-10, max_iter=1000000).fit(Zw, yw)
    print('130 s', sc, o.coef_.round(4), o.intercept_.round(4), 'dw', abs(o.coef_ - l.coef_).max(), 'epochs', o.n_iter_)
s = svm.SVC(kernel='linear', C=1).fit(Zw, yw); print('SVC', s.coef_.round(4), s.intercept_.round(4), len(s.support_))
Z13 = StandardScaler().fit_transform(wi.data); l = svm.LinearSVC().fit(Z13, wi.target); s = svm.SVC(kernel='linear').fit(Z13, wi.target)
print('ovr coef', l.coef_.shape, 'ovo coef', s.coef_.shape, 'agree', np.mean(l.predict(Z13) == s.predict(Z13)), 'train', l.score(Z13, wi.target), s.score(Z13, wi.target))
print('dual auto 178x13', svm._classes._validate_dual_parameter('auto', 'squared_hinge', 'l2', 'ovr', Z13), '10x13', svm._classes._validate_dual_parameter('auto', 'squared_hinge', 'l2', 'ovr', Z13[:10]))
