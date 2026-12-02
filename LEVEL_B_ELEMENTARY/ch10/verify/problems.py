"""Data tables and given values of Problems 10-1 to 10-3."""
import warnings; warnings.simplefilter('ignore')
import os, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.neighbors import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LinearRegression
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print('==== 10-1 breast cancer')
bc = load_breast_cancer(); X, y = bc.data, bc.target; names = bc.feature_names
Z = StandardScaler().fit_transform(X); n = len(y); nk = np.bincount(y); print('n', n, 'nk (malignant, benign)', nk)
C = np.array([Z[y == k].mean(0) for k in (0, 1)])
s = np.sqrt(((Z - C[y])**2).sum(0) / (n - 2)); s0 = np.median(s); m = np.sqrt(1 / nk - 1 / n)
print('s0', s0.round(4), 'm', m.round(4))
d = C / (m[:, None] * (s + s0))
sel = [0, 1, 4, 9, 11, 14, 22, 27]
rows = []
for j in sel:
    rows.append([names[j], C[0, j].round(3), C[1, j].round(3), s[j].round(3), d[0, j].round(3), d[1, j].round(3)])
    print(f'{names[j]:24s} mal {C[0,j]:7.3f} ben {C[1,j]:7.3f} s {s[j]:.3f} d {d[0,j]:7.3f} {d[1,j]:7.3f}')
pd.DataFrame(rows, columns=['feature', 'mean_malignant', 'mean_benign', 'pooled_sd', 'd_malignant', 'd_benign']).to_csv(os.path.join(D, 'cancer_centroids.csv'), index=False)
ref = NearestCentroid().fit(Z, y); print('d check', np.allclose(ref.deviations_, d))
print('ratio d_mal/d_ben', (d[0] / d[1])[:3].round(4), 'predicted -(n_b m_b)/(n_m m_m)', (-(nk[1] * m[1]) / (nk[0] * m[0])).round(4))
for th in [None, 2, 4, 6, 8, 10, 12, 14]:
    mm = NearestCentroid(shrink_threshold=th).fit(Z, y); kept = (np.abs(mm.deviations_) > 0).any(0).sum() if th else 30
    acc = cross_val_score(make_pipeline(StandardScaler(), NearestCentroid(shrink_threshold=th)), X, y, cv=cv).mean()
    print(f'  Delta {th}: kept {kept} cv acc {acc:.3f}')
print('  LDA', cross_val_score(make_pipeline(StandardScaler(), LDA()), X, y, cv=cv).mean().round(3),
      '5-NN', cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), X, y, cv=cv).mean().round(3))
print('==== 10-2 engel')
e = sm.datasets.engel.load_pandas().data; e.to_csv(os.path.join(D, 'engel.csv'), index=False)
print(e.shape, 'income range', e.income.min().round(1), e.income.max().round(1))
top = e.sort_values('income').tail(8); print(top.round(1).to_string())
xi, yi = e.income.values, e.foodexp.values
for z, r in [(2000, 200), (2000, 300)]:
    dd = np.abs(xi - z); ins = dd <= r
    print(f'z={z} r={r}: n={ins.sum()} incomes {xi[ins].round(1)} food {yi[ins].round(1)}')
    print('  uniform', yi[ins].mean().round(2), 'distance', (yi[ins] / dd[ins]).sum().round(4) / (1 / dd[ins]).sum().round(4), np.average(yi[ins], weights=1 / dd[ins]).round(2))
    print('  sk', RadiusNeighborsRegressor(radius=r).fit(xi[:, None], yi).predict([[z]]).round(2), RadiusNeighborsRegressor(radius=r, weights='distance').fit(xi[:, None], yi).predict([[z]]).round(2))
for z, r in [(2400, 150), (3500, 500)]:
    dd = np.abs(xi - z); ins = dd <= r
    print(f'hand z={z} r={r}: n={ins.sum()} incomes {xi[ins].round(1)} d {dd[ins].round(1)} food {yi[ins].round(1)}')
    if ins.sum():
        print('  uniform', yi[ins].mean().round(2), 'distance', np.average(yi[ins], weights=1 / dd[ins]).round(2),
              'sk', RadiusNeighborsRegressor(radius=r, weights='distance').fit(xi[:, None], yi).predict([[z]]).round(2))
print('lowest incomes', np.sort(xi)[:3].round(1))
kf = KFold(5, shuffle=True, random_state=0)
for r in [50, 100, 200, 400]:
    mdl = RadiusNeighborsRegressor(radius=r).fit(xi[:, None], yi)
    p = mdl.predict(None); print(f'  raw r={r}: LOO empty {np.isnan(p).sum()}')
lx = np.log(xi)
for r in [0.05, 0.1, 0.2, 0.3]:
    p = RadiusNeighborsRegressor(radius=r).fit(lx[:, None], yi).predict(None)
    ok = ~np.isnan(p); print(f'  log r={r}: LOO empty {(~ok).sum()} R2 on non-empty {1 - ((yi[ok]-p[ok])**2).sum()/((yi[ok]-yi[ok].mean())**2).sum():.3f}')
lr = LinearRegression().fit(xi[:, None], yi); print('  linear slope', lr.coef_.round(4), 'intercept', lr.intercept_.round(2))
print('==== 10-3 iris')
ir = load_iris(); Xi, yi3 = ir.data, ir.target
rows = []
for k in range(3):
    mu = Xi[yi3 == k].mean(0); me = np.median(Xi[yi3 == k], 0)
    rows.append([ir.target_names[k], 'mean', *mu.round(3)]); rows.append([ir.target_names[k], 'median', *me])
    print(ir.target_names[k], 'mean', mu.round(3), 'median', me)
pd.DataFrame(rows, columns=['species', 'statistic', 'sepal_length', 'sepal_width', 'petal_length', 'petal_width']).to_csv(os.path.join(D, 'iris_centroids.csv'), index=False)
q = np.array([[6.0, 2.8, 4.9, 1.6]])
for met in ['euclidean', 'manhattan']:
    mdl = NearestCentroid(metric=met).fit(Xi, yi3)
    dd = (np.abs(mdl.centroids_ - q).sum(1) if met == 'manhattan' else np.linalg.norm(mdl.centroids_ - q, axis=1))
    print(met, 'dist', dd.round(3), 'class', mdl.predict(q))
for met in ['euclidean', 'manhattan']:
    print(' cv', met, cross_val_score(NearestCentroid(metric=met), Xi, yi3, cv=cv).mean().round(3))
print(' LDA', cross_val_score(LDA(), Xi, yi3, cv=cv).mean().round(3))
P = Xi[:, 2:]
for r in [0.1, 0.2, 0.3, 0.5, 1.0]:
    mdl = RadiusNeighborsClassifier(radius=r, outlier_label='most_frequent').fit(P, yi3)
    cnt = np.array([len(i) for i in mdl.radius_neighbors(None, return_distance=False)])
    print(f'  petal r={r}: LOO acc {mdl.score(None, yi3):.3f} empty {(cnt==0).sum()}')
far = np.array([[3.0, 2.5]])
mdl = RadiusNeighborsClassifier(radius=0.5, outlier_label='most_frequent').fit(P, yi3)
print(' far flower proba', mdl.predict_proba(far), mdl.predict(far), 'outlier_label_', mdl.outlier_label_)
mdl = RadiusNeighborsClassifier(radius=0.5, outlier_label=-1).fit(P, yi3)
print(' label -1 ->', mdl.predict(far), mdl.predict_proba(far))
q = np.array([4.9, 1.6]); dd = np.linalg.norm(P - q, axis=1)
for r in (0.3, 0.15):
    ins = dd <= r; print(f'iris (e) r={r}: classes', np.bincount(yi3[ins], minlength=3), 'dists', np.sort(dd[ins]).round(4))
    for w in ['uniform', 'distance']: print('  ', w, RadiusNeighborsClassifier(radius=r, weights=w).fit(P, yi3).predict_proba([q]).round(3))
