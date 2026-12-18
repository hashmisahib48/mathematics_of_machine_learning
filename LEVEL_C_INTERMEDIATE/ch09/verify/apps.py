"""Numbers of Section 9.7 and of the scikit-learn notes in Section 9.6."""
import warnings, numpy as np, statsmodels.api as sm
from sklearn import svm
from sklearn.datasets import load_breast_cancer, load_digits, load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import brier_score_loss
cv = StratifiedKFold(10, shuffle=True, random_state=0); kf = KFold(10, shuffle=True, random_state=0)
bc = load_breast_cancer(); X, y = bc.data, bc.target
pipe = lambda m: make_pipeline(StandardScaler(), m)
print('== tumors')
for k in ['linear', 'rbf', 'poly', 'sigmoid']:
    print(k, 'CV %.4f' % cross_val_score(pipe(svm.SVC(kernel=k)), X, y, cv=cv).mean())
Cs, gs = [0.1, 1, 10, 100], [0.001, 0.01, 0.1, 1]
g = GridSearchCV(pipe(svm.SVC()), {'svc__C': Cs, 'svc__gamma': gs}, cv=cv).fit(X, y)
R = g.cv_results_['mean_test_score'].reshape(len(Cs), len(gs)); print(np.round(R * 100, 2)); print('best', g.best_params_, round(g.best_score_ * 100, 2))
Z = StandardScaler().fit_transform(X); m = svm.SVC().fit(Z, y); print('default nSV', m.n_support_, 'gamma', m._gamma)
mb = svm.SVC(C=g.best_params_['svc__C'], gamma=g.best_params_['svc__gamma']).fit(Z, y); print('best nSV', mb.n_support_)
for nu in [0.05, 0.1, 0.2, 0.5]:
    n = svm.NuSVC(nu=nu, tol=1e-8).fit(Z, y); f = n.decision_function(Z); mg = np.where(y == 1, 1, -1) * f
    print('nu', nu, 'SVs', len(n.support_), 'frac %.3f' % (len(n.support_) / 569), 'margin err', np.sum(mg < 1 - 1e-4), 'C_eq %.4f' % abs(n.dual_coef_).max(),
          'CV %.4f' % cross_val_score(pipe(svm.NuSVC(nu=nu)), X, y, cv=cv).mean())
print('== calibration')
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    p = svm.SVC(probability=True, random_state=0).fit(Z, y); A, B = p.probA_[0], p.probB_[0]
    f = p.decision_function(Z); P1 = p.predict_proba(Z)[:, 1]
    print('libsvm A %.4f B %.4f f* %.4f' % (A, B, -B / A), 'disagree', np.sum((P1 > 0.5) != (p.predict(Z) == 1)),
          'check sigmoid', abs(P1 - 1 / (1 + np.exp(A * f + B))).max())
    print('  disagreeing f', f[(P1 > 0.5) != (p.predict(Z) == 1)], P1[(P1 > 0.5) != (p.predict(Z) == 1)])
    for rs in [1, 2, 3]:
        q = svm.SVC(probability=True, random_state=rs).fit(Z, y); print('  rs', rs, q.probA_, q.probB_)
c = CalibratedClassifierCV(svm.SVC(), ensemble=False).fit(Z, y); cal = c.calibrated_classifiers_[0].calibrators[0]
print('CCV a %.4f b %.4f' % (cal.a_, cal.b_), 'f*', -cal.b_ / cal.a_, 'disagree', np.sum((c.predict_proba(Z)[:, 1] > 0.5) != (svm.SVC().fit(Z, y).predict(Z) == 1)))
print('  CCV cv', c.cv, 'n calibrated', len(c.calibrated_classifiers_))
from sklearn.model_selection import cross_val_predict
pr = cross_val_predict(pipe(CalibratedClassifierCV(svm.SVC(), ensemble=False)), X, y, cv=cv, method='predict_proba')[:, 1]
print('  CV brier %.4f' % brier_score_loss(y, pr))
print('== digits')
dg = load_digits(); Xd, yd = dg.data, dg.target
m = svm.SVC().fit(Xd, yd); print('gamma', m._gamma, 1 / (64 * Xd.var()), 'nSV', m.n_support_.sum(), m.dual_coef_.shape, 'df ovr', m.decision_function(Xd[:2]).shape,
                                    'ovo', svm.SVC(decision_function_shape='ovo').fit(Xd, yd).decision_function(Xd[:2]).shape)
for k in ['linear', 'rbf', 'poly', 'sigmoid']:
    print(k, 'CV %.4f' % cross_val_score(svm.SVC(kernel=k), Xd, yd, cv=cv).mean())
print('std rbf CV %.4f' % cross_val_score(pipe(svm.SVC()), Xd, yd, cv=cv).mean())
print('C10 CV %.4f' % cross_val_score(svm.SVC(C=10), Xd, yd, cv=cv).mean())
print('== diabetes')
db = load_diabetes(); Xb, yb = db.data, db.target
print('y range', yb.min(), yb.max(), 'sd %.1f' % yb.std())
print('lin R2 %.4f' % cross_val_score(LinearRegression(), Xb, yb, cv=kf).mean())
for C in [1, 10, 100, 1000]:
    for e in [0.1, 10, 30]:
        print(' SVR C', C, 'eps', e, 'R2 %.4f' % cross_val_score(pipe(svm.SVR(C=C, epsilon=e)), Xb, yb, cv=kf).mean(),
              'nSV', len(svm.SVR(C=C, epsilon=e).fit(StandardScaler().fit_transform(Xb), yb).support_))
for nu in [0.2, 0.5, 0.8]:
    Zb = StandardScaler().fit_transform(Xb); r = svm.NuSVR(nu=nu, C=100).fit(Zb, yb); res = yb - r.predict(Zb)
    print(' NuSVR nu', nu, 'C 100 R2 %.4f' % cross_val_score(pipe(svm.NuSVR(nu=nu, C=100)), Xb, yb, cv=kf).mean(), 'nSV', len(r.support_), 'frac %.3f' % (len(r.support_) / 442))
print('== engel')
en = sm.datasets.engel.load_pandas().data; xe, ye = en[['income']].values, en.foodexp.values
print('n', len(ye), 'income range', xe.min(), xe.max(), 'food', ye.min(), ye.max())
