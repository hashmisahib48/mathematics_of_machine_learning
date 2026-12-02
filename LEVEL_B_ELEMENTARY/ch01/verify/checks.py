"""Numbers quoted in the text of Chapter 1 that are not printed by a listing."""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.cluster import KMeans
X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
print('train/test sizes', len(y_tr), len(y_te), 'test class counts', np.bincount(y_te), 'train', np.bincount(y_tr))
for name, est in [('knn', KNeighborsClassifier()), ('gnb', GaussianNB()), ('tree', DecisionTreeClassifier(max_depth=3, random_state=0))]:
    p = make_pipeline(StandardScaler(), est).fit(X_tr, y_tr); print(name, 'test correct', (p.predict(X_te) == y_te).sum(), 'of', len(y_te))
S = StandardScaler().fit_transform(X)
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(S); T = np.zeros((3, 3), int); np.add.at(T, (y, km.labels_), 1)
print('k-means: wines in the majority cluster of their cultivar', T.max(1).sum())
lda = LinearDiscriminantAnalysis().fit(S, y); print('LDA directions', lda.scalings_.shape, 'ratio', lda.explained_variance_ratio_.round(4), 'transform == (X - xbar) V', np.allclose(lda.transform(S), (S - lda.xbar_) @ lda.scalings_[:, :2]))
las = Lasso(alpha=0.05).fit(S[:, 1:], S[:, 0]); nm = load_wine().feature_names[1:]
print('lasso nonzero', [(nm[j], round(c, 3)) for j, c in enumerate(las.coef_) if c != 0])
print('wine sizes', X.shape, np.bincount(y))
print('alcohol range', X[:, 0].min(), X[:, 0].max())
