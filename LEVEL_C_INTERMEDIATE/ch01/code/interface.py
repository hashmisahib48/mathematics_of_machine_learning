# The methods of Level C estimators, on the standardized wines.
import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.ensemble import AdaBoostClassifier as Ada

X, y = load_wine(return_X_y=True)
S = StandardScaler().fit_transform(X)
pca = PCA(n_components=2).fit(S)
ipca = IncrementalPCA(n_components=2)
for batch in np.array_split(np.arange(178), 4):
    ipca.partial_fit(S[batch])                # one batch at a time
print("variance shares:", pca.explained_variance_ratio_.round(3),
      ipca.explained_variance_ratio_.round(3))
ward = AgglomerativeClustering(n_clusters=3)
print("Ward sizes:", np.bincount(ward.fit_predict(S)),
      "predict?", hasattr(ward, "predict"),
      hasattr(KMeans(), "predict"))
gm = GaussianMixture(n_components=3, random_state=0).fit(S)
print("log densities:", gm.score_samples(S[[0, 60]]).round(2))
svc = SVC().fit(S, y)
print("scores of wine 60:", svc.decision_function(S[[60]]).round(2))
rf = RF(oob_score=True, random_state=0).fit(S, y)
print("out-of-bag accuracy:", round(rf.oob_score_, 3),
      "P(wine 60):", rf.predict_proba(S[[60]]).round(2))
ada = Ada(random_state=0).fit(S, y)
acc = [np.mean(p == y) for p in ada.staged_predict(S)]
print("AdaBoost training accuracy after 1, 5, 50 rounds:",
      [float(round(acc[k], 3)) for k in (0, 4, 49)])
