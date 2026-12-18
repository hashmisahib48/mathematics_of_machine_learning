"""Numbers of Section 10.7."""
import warnings, numpy as np, statsmodels.api as sm
warnings.simplefilter('ignore')
from sklearn.datasets import load_diabetes, load_digits, load_breast_cancer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
cv = KFold(10, shuffle=True, random_state=0)
print('--- diabetes')
X, y = load_diabetes(return_X_y=True)
S = lambda m: cross_val_score(m, X, y, cv=cv).mean()
print('LS %.3f' % S(LinearRegression()))
print('KRR rbf default raw y %.3f' % S(make_pipeline(StandardScaler(), KernelRidge(kernel='rbf'))))
print('KRR rbf default centred y %.3f' % S(TransformedTargetRegressor(make_pipeline(StandardScaler(), KernelRidge(kernel='rbf')), transformer=StandardScaler())))
gk = GridSearchCV(TransformedTargetRegressor(make_pipeline(StandardScaler(), KernelRidge(kernel='rbf')), transformer=StandardScaler()),
                  {'regressor__kernelridge__alpha': [0.1, 0.3, 1, 3, 10, 30], 'regressor__kernelridge__gamma': [0.001, 0.003, 0.01, 0.03, 0.1]}, cv=cv).fit(X, y)
print('KRR grid', gk.best_params_, '%.3f' % gk.best_score_)
R = gk.cv_results_['mean_test_score'].reshape(6, 5); print(np.round(R, 3))
gs = GridSearchCV(make_pipeline(StandardScaler(), SVR()), {'svr__C': [10, 30, 100, 300], 'svr__gamma': [0.001, 0.003, 0.01, 0.03], 'svr__epsilon': [5, 10, 20, 40]}, cv=cv).fit(X, y)
print('SVR grid', gs.best_params_, '%.3f' % gs.best_score_, 'nSV', len(gs.best_estimator_.fit(X, y)[-1].support_))
gr = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': [0.1, 1, 3, 10, 30]}, cv=cv).fit(X, y); print('ridge', gr.best_params_, '%.3f' % gr.best_score_)
best = gk.best_estimator_.fit(X, y); dc = best.regressor_[-1].dual_coef_; print('KRR nonzero', np.sum(np.abs(dc) > 1e-12), 'of', len(dc))
print('--- nile')
nl = sm.datasets.nile.load_pandas().data; v = nl.volume.values; yr = nl.year.values
print('n', len(v), 'mean %.1f sd0 %.1f sd1 %.1f' % (v.mean(), v.std(), v.std(ddof=1)))
zs = (v - v.mean()) / v.std()
for rule in ['scott', 'silverman']:
    h = KernelDensity(bandwidth=rule).fit(zs[:, None]).bandwidth_; print(rule, 'h std %.4f' % h, 'h data %.1f' % (h * v.std()))
hs = np.linspace(20, 200, 37)
gg = GridSearchCV(KernelDensity(), {'bandwidth': hs}, cv=KFold(10, shuffle=True, random_state=0)).fit(v[:, None]); print('CV bw', gg.best_params_, 'score %.2f' % gg.best_score_)
loo = []
for h in hs:
    kd = [KernelDensity(bandwidth=h).fit(np.delete(v, i)[:, None]).score_samples([[v[i]]])[0] for i in range(len(v))]; loo.append(sum(kd))
print('LOO best h', hs[int(np.argmax(loo))], 'loglik %.2f' % max(loo))
b1, b2 = v[yr < 1899], v[yr >= 1899]; print('before 1899 n=%d mean %.1f; after n=%d mean %.1f' % (len(b1), b1.mean(), len(b2), b2.mean()))
# modes of the silverman-rule KDE
hsil = KernelDensity(bandwidth='silverman').fit(zs[:, None]).bandwidth_ * v.std()
for h in [25, hsil, 150]:
    g = np.linspace(400, 1450, 2101); p = np.exp(KernelDensity(bandwidth=h).fit(v[:, None]).score_samples(g[:, None]))
    mx = [g[i] for i in range(1, len(g) - 1) if p[i] > p[i - 1] and p[i] > p[i + 1]]; print('h %.1f modes' % h, np.round(mx))
# KRR trend over the years
t = ((yr - yr.mean()) / yr.std())[:, None]
for a, gm in [(1, 1), (1, 10), (0.1, 30)]:
    k = TransformedTargetRegressor(KernelRidge(kernel='rbf', alpha=a, gamma=gm), transformer=StandardScaler()).fit(t, v)
    f = k.predict(t); print('nile KRR alpha', a, 'gamma', gm, 'f(1871..1970 sel)', np.round(f[[0, 20, 27, 28, 40, 99]]), 'R2 %.3f' % k.score(t, v))
print('--- digits KDE classifier')
Xd, yd = load_digits(return_X_y=True)
from sklearn.base import BaseEstimator, ClassifierMixin
class KDEClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, bandwidth=1.0): self.bandwidth = bandwidth
    def fit(self, X, y):
        self.classes_ = np.unique(y); self.m_ = [KernelDensity(bandwidth=self.bandwidth).fit(X[y == c]) for c in self.classes_]
        self.lp_ = np.log([np.mean(y == c) for c in self.classes_]); return self
    def predict(self, X): return self.classes_[np.argmax(np.array([m.score_samples(X) for m in self.m_]).T + self.lp_, 1)]
cvs = StratifiedKFold(10, shuffle=True, random_state=0)
from scipy.special import logsumexp
from sklearn.metrics.pairwise import euclidean_distances
def exact_acc(h):
    acc = []
    for tr, te in cvs.split(Xd, yd):
        D2 = euclidean_distances(Xd[te], Xd[tr], squared=True); L = []
        for c in range(10):
            m = yd[tr] == c
            L.append(logsumexp(-D2[:, m] / (2 * h * h), 1) - np.log(m.sum()) + np.log(m.mean()))
        acc.append(np.mean(np.argmax(L, 0) == yd[te]))
    return np.mean(acc)
for h in [1, 2, 3, 4, 6, 8]:
    print('KDE clf h', h, 'sklearn %.4f' % cross_val_score(KDEClassifier(h), Xd, yd, cv=cvs).mean(), 'exact %.4f' % exact_acc(h))
A = Xd[yd == 3]; Q = Xd[yd == 0]
for h in [1, 2, 4, 8]:
    S = KernelDensity(bandwidth=h).fit(A).score_samples(Q)
    B = logsumexp(-euclidean_distances(Q, A, squared=True) / (2 * h * h), 1) - np.log(len(A)) - 32 * np.log(2 * np.pi * h * h)
    print('digits 3 at 0s h', h, 'max overestimate %.1f' % (S - B).max(), 'min %.2g' % (S - B).min(), 'exact range %.0f %.0f' % (B.min(), B.max()))
print('GaussianNB %.4f' % cross_val_score(GaussianNB(), Xd, yd, cv=cvs).mean())
