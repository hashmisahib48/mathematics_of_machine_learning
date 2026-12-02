"""Numbers of the iris and breast-cancer applications in 9.7."""
import numpy as np, warnings
warnings.simplefilter('ignore')
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L, QuadraticDiscriminantAnalysis as Q
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.covariance import ledoit_wolf_shrinkage
cv = StratifiedKFold(5, shuffle=True, random_state=0)
def run(m, X, y):
    r = cross_validate(m, X, y, cv=cv, scoring=['accuracy', 'neg_log_loss'])
    return f"{r['test_accuracy'].mean():.3f} {-r['test_neg_log_loss'].mean():.3f}"
X, y = load_iris(return_X_y=True)
print('IRIS (accuracy, log loss)')
for n, m in [('LDA', L()), ('QDA', Q()), ('QDA r=0.1', Q(reg_param=0.1)), ('GNB', GaussianNB())]:
    print(' ', n, 'all4', run(m, X, y), 'petals', run(m, X[:, 2:], y))
l = L().fit(X, y); print('  ratio', l.explained_variance_ratio_.round(4))
for k in range(3):
    S = np.cov(X[y == k].T, bias=True); print('  class', k, 'det', f'{np.linalg.det(S):.3e}', 'trace', S.trace().round(3))
print('  det pooled', f'{np.linalg.det(L(store_covariance=True).fit(X, y).covariance_):.3e}')
q = Q().fit(X, y); P = q.predict(X); print('  QDA train errors', (P != y).sum(), 'LDA', (l.predict(X) != y).sum())
X, y = load_breast_cancer(return_X_y=True)
print('CANCER', X.shape, np.bincount(y))
print('  smallest variances', np.sort(X.var(0))[:3])
S = lambda m: make_pipeline(StandardScaler(), m)
for n, m in [('LDA', L()), ('LDA auto', L(solver='lsqr', shrinkage='auto')), ('LDA 0.5', L(solver='lsqr', shrinkage=0.5)),
             ('std QDA r=0.1', S(Q(reg_param=0.1))), ('std QDA r=0.5', S(Q(reg_param=0.5))), ('GNB', GaussianNB())]:
    print(' ', n, run(m, X, y))
for n, m in [('QDA raw', Q()), ('std QDA', S(Q()))]:
    try: m.fit(X, y); print(' ', n, 'ok')
    except Exception as e: print(' ', n, type(e).__name__, str(e)[:70])
for k in range(2):
    Z = StandardScaler().fit_transform(X[y == k]); print('  LW alpha class', k, round(ledoit_wolf_shrinkage(Z), 4))
    ev = np.linalg.eigvalsh(np.cov(Z.T, bias=True)); print('   std eig min/max', f'{ev.min():.2e} {ev.max():.2f}')
print('  small training sets: n_train, LDA, LDA auto, std QDA r=0.5 (mean of 50 splits)')
for ntr in (20, 40, 60, 100, 200):
    a = {0: [], 1: [], 2: []}
    for rep in range(50):
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=ntr, stratify=y, random_state=rep)
        a[0].append(L().fit(Xtr, ytr).score(Xte, yte))
        a[1].append(L(solver='lsqr', shrinkage='auto').fit(Xtr, ytr).score(Xte, yte))
        try: a[2].append(S(Q(reg_param=0.5)).fit(Xtr, ytr).score(Xte, yte))
        except Exception: a[2].append(np.nan)
    print('  ', ntr, ' '.join(f'{np.mean(v):.3f}' for v in a.values()))
from sklearn.model_selection import cross_val_predict
print('  priors on cancer: recall malignant, recall benign, accuracy (5-fold CV predictions)')
for pr in (None, [0.5, 0.5], [0.7, 0.3]):
    P = cross_val_predict(L(solver='lsqr', shrinkage='auto', priors=pr), X, y, cv=cv)
    print('  ', pr, round(((P == 0) & (y == 0)).sum() / (y == 0).sum(), 3), round(((P == 1) & (y == 1)).sum() / (y == 1).sum(), 3), round((P == y).mean(), 3), 'missed malignant', int(((P == 1) & (y == 0)).sum()))
