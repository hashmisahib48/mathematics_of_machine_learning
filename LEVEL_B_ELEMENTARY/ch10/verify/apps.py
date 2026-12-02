"""Numbers quoted in Sections 10.6 and 10.7 (besides the listings)."""
import warnings; warnings.simplefilter('ignore')
import numpy as np
from sklearn.datasets import load_wine, load_digits, load_diabetes
from sklearn.neighbors import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import r2_score
cv = StratifiedKFold(5, shuffle=True, random_state=0)
X, y = load_wine(return_X_y=True)
cvs = lambda m, A=X, b=y: cross_val_score(m, A, b, cv=cv).mean().round(3)
print('wine 5-fold: raw NC', cvs(NearestCentroid()), 'std NC', cvs(make_pipeline(StandardScaler(), NearestCentroid())),
      'std manhattan', cvs(make_pipeline(StandardScaler(), NearestCentroid(metric='manhattan'))),
      'LDA', cvs(LDA()), 'std 5-NN', cvs(make_pipeline(StandardScaler(), KNeighborsClassifier())))
# LDA with identity covariance = nearest centroid: check on standardized wine
Xs = StandardScaler().fit_transform(X)
nc = NearestCentroid().fit(Xs, y); C = nc.centroids_
g = Xs @ C.T - 0.5 * (C**2).sum(1)
print('linear scores reproduce NC:', np.array_equal(g.argmax(1), nc.predict(Xs)))
# predict vs predict_proba disagreement (raw wine)
ncr = NearestCentroid().fit(X, y)
print('raw wine: predict != argmax proba for', (ncr.predict(X) != ncr.classes_[ncr.predict_proba(X).argmax(1)]).sum(), 'of 178;',
      'train acc predict', (ncr.predict(X) == y).mean().round(3), 'proba', (ncr.predict_proba(X).argmax(1) == y).mean().round(3))
nce = NearestCentroid(priors='empirical').fit(X, y)
print('empirical priors predict acc', (nce.predict(X) == y).mean().round(3), 'priors', nce.class_prior_.round(3))
# radius by leave-one-out on standardized wine
print('wine LOO radius:')
for r in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
    m = RadiusNeighborsClassifier(radius=r, outlier_label='most_frequent').fit(Xs, y)
    cnt = np.array([len(i) for i in m.radius_neighbors(None, return_distance=False)])
    print(f'  r={r} loo acc {m.score(None, y):.3f} empty {(cnt==0).sum()} median {np.median(cnt):.0f}')
# check LOO equivalence for one r
from sklearn.model_selection import LeaveOneOut
m = RadiusNeighborsClassifier(radius=3.5, outlier_label='most_frequent')
print('  LOO check r=3.5', cross_val_score(m, Xs, y, cv=LeaveOneOut()).mean().round(3))
print('  5-fold radius 3.5 in pipeline', cvs(make_pipeline(StandardScaler(), RadiusNeighborsClassifier(radius=3.5, outlier_label='most_frequent'))))
# digits
Xd, yd = load_digits(return_X_y=True)
print('digits 5-fold: NC', cvs(NearestCentroid(), Xd, yd), 'manhattan', cvs(NearestCentroid(metric='manhattan'), Xd, yd),
      'shrink 2', cvs(NearestCentroid(shrink_threshold=2.0), Xd, yd), 'LDA', cvs(LDA(), Xd, yd), '1-NN', cvs(KNeighborsClassifier(1), Xd, yd))
d1 = NearestNeighbors(n_neighbors=2).fit(Xd).kneighbors(Xd)[0][:, 1]
print('digits nn distance median', np.median(d1).round(2), 'max', d1.max().round(2))
for r in [20, 25, 30, 35]:
    m = RadiusNeighborsClassifier(radius=r, weights='distance', outlier_label='most_frequent').fit(Xd, yd)
    cnt = np.array([len(i) for i in m.radius_neighbors(None, return_distance=False)])
    print(f'  digits r={r} loo acc {m.score(None, yd):.3f} empty {(cnt==0).sum()} median {np.median(cnt):.0f}')
ncd = NearestCentroid().fit(Xd, yd); print('digits zero-sd pixels', (ncd.within_class_std_dev_ == 0).sum())
# diabetes knn baseline on the split of Listing 10.6
Xb, yb = load_diabetes(return_X_y=True)
A, B, ytr, yte = train_test_split(Xb, yb, test_size=0.25, random_state=0)
sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
print('diabetes 40-NN R2', round(r2_score(yte, KNeighborsRegressor(40).fit(A, ytr).predict(B)), 3))
try:
    r2_score(yte, RadiusNeighborsRegressor(radius=2.0).fit(A, ytr).predict(B))
except ValueError as e: print('r2 with NaN raises ValueError:', str(e)[:60])
