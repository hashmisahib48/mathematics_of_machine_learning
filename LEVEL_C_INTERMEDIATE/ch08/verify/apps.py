import numpy as np, warnings, time
from sklearn import svm
from sklearn.linear_model import SGDClassifier
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
warnings.simplefilter('ignore')
cv = StratifiedKFold(10, shuffle=True, random_state=0)
bc = load_breast_cancer(); X, y = bc.data, bc.target; Z = StandardScaler().fit_transform(X); n = len(y)
print('== breast cancer', X.shape, np.bincount(y))
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    s = svm.SVC(kernel='linear', C=C).fit(Z, y); a = np.abs(s.dual_coef_[0])
    m = s.decision_function(Z) * np.where(y == 1, 1, -1)
    acc = cross_val_score(make_pipeline(StandardScaler(), svm.SVC(kernel='linear', C=C)), X, y, cv=cv).mean()
    print(f'C={C:g} nSV={len(s.support_)} bounded={np.sum(a > C*(1-1e-6))} free={np.sum(a < C*(1-1e-6))} width={2/np.linalg.norm(s.coef_):.3f} trainerr={np.mean(m<0):.4f} cv={acc:.4f} ||w||={np.linalg.norm(s.coef_):.3f}')
for est, nm in [(svm.LinearSVC(), 'LinearSVC default'), (svm.LinearSVC(loss='hinge'), 'LinearSVC hinge'), (svm.LinearSVC(C=0.1), 'LinearSVC C=0.1'),
                (LogisticRegression(), 'logistic')]:
    print(nm, round(cross_val_score(make_pipeline(StandardScaler(), est), X, y, cv=cv).mean(), 4))
l = svm.LinearSVC().fit(Z, y); print('LinearSVC default n_iter_', l.n_iter_, 'dual chosen', svm._classes._validate_dual_parameter('auto', 'squared_hinge', 'l2', 'ovr', Z))
# C versus alpha
C = 0.1; s = svm.SVC(kernel='linear', C=C).fit(Z, y); w = s.coef_[0]
for seed in range(3):
    g = SGDClassifier(loss='hinge', alpha=1/(n*C), max_iter=1000, tol=None, random_state=seed, average=True).fit(Z, y)
    v = g.coef_[0]; print('SGD alpha', 1/(n*C), 'cos', round(v@w/np.linalg.norm(v)/np.linalg.norm(w), 4), 'norm ratio', round(np.linalg.norm(v)/np.linalg.norm(w), 4), 'b', round(g.intercept_[0], 4), round(s.intercept_[0], 4), 'agree', np.mean(g.predict(Z) == s.predict(Z)))
def obj(w, b): return 0.5 * w @ w + C * np.maximum(0, 1 - np.where(y==1,1,-1) * (Z @ w + b)).sum()
print('primal obj SVC', round(obj(w, s.intercept_[0]), 4), 'SGD', round(obj(g.coef_[0], g.intercept_[0]), 4))
print('== iris')
ir = load_iris(); Xi, yi = ir.data, ir.target
for est, nm in [(svm.LinearSVC(), 'LinearSVC ovr'), (svm.SVC(kernel='linear'), 'SVC ovo'), (LinearDiscriminantAnalysis(), 'LDA')]:
    print(nm, round(cross_val_score(make_pipeline(StandardScaler(), est), Xi, yi, cv=cv).mean(), 4))
Zi = StandardScaler().fit_transform(Xi)
l = svm.LinearSVC().fit(Zi, yi); s = svm.SVC(kernel='linear').fit(Zi, yi)
print('LinearSVC coef shape', l.coef_.shape, 'train acc', l.score(Zi, yi), 'SVC coef shape', s.coef_.shape, 'n_support', s.n_support_, 'train', s.score(Zi, yi))
print('LinearSVC ovr train errors per class problem', [np.mean((l.decision_function(Zi)[:, k] > 0) != (yi == k)) for k in range(3)])
# setosa vs others hard margin on petals
P = Xi[:, 2:]; t = (yi == 0)
h = svm.SVC(kernel='linear', C=1e6).fit(P, t); print('setosa hard margin w', h.coef_.round(4), 'b', h.intercept_.round(4), 'SV', h.support_, P[h.support_], 'width', round(2/np.linalg.norm(h.coef_), 4), 'alpha', h.dual_coef_.round(4))
print('== wine')
wi = load_wine(); Xw, yw = wi.data, wi.target
for est, nm in [(svm.LinearSVC(), 'LinearSVC'), (svm.LinearSVC(C=0.01), 'LinearSVC C=0.01'), (svm.SVC(kernel='linear'), 'SVC'), (svm.LinearSVC(penalty='l1'), 'LinearSVC l1')]:
    print(nm, round(cross_val_score(make_pipeline(StandardScaler(), est), Xw, yw, cv=cv).mean(), 4))
Zw = StandardScaler().fit_transform(Xw)
l1 = svm.LinearSVC(penalty='l1', C=0.1).fit(Zw, yw); print('l1 C=0.1 nonzero per class', (l1.coef_ != 0).sum(1), 'cv', round(cross_val_score(make_pipeline(StandardScaler(), svm.LinearSVC(penalty='l1', C=0.1)), Xw, yw, cv=cv).mean(), 4))
for k in range(3): print(' class', k, [wi.feature_names[j] for j in np.flatnonzero(l1.coef_[k])])
print('dual auto l1:', svm._classes._validate_dual_parameter('auto', 'squared_hinge', 'l1', 'ovr', Zw), 'hinge:', svm._classes._validate_dual_parameter('auto', 'hinge', 'l2', 'ovr', Zw))
for s_ in [1, 10, 100]:
    l = svm.LinearSVC(C=0.01, intercept_scaling=s_, max_iter=100000).fit(Zw, yw); print('wine C=0.01 s', s_, 'intercepts', l.intercept_.round(4))
print('wine SVC C=0.01 ovo intercepts', svm.SVC(kernel='linear', C=0.01).fit(Zw, yw).intercept_.round(4))
