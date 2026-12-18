# What Level C adds: a first result of each part, on the wines.
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score as ari
from sklearn import cluster, mixture, svm, linear_model, tree
from sklearn import ensemble as en

X, y = load_wine(return_X_y=True)
S = StandardScaler().fit_transform(X)
for m in [cluster.KMeans(3, n_init=10, random_state=0),
          cluster.AgglomerativeClustering(3),
          mixture.GaussianMixture(3, random_state=0)]:
    print(f"{type(m).__name__:23s} ARI {ari(y, m.fit_predict(S)):.3f}")
sv = svm.SVC(kernel="linear").fit(S, y)
print("linear SVM: support vectors", sv.n_support_.sum(), "of 178")
Z = X[:, [1, 10]]                          # malic acid and hue
for m in [linear_model.LogisticRegression(), svm.SVC()]:
    cv = cross_val_score(make_pipeline(StandardScaler(), m), Z, y)
    print(f"two features, {type(m).__name__:18s} {cv.mean():.3f}")
for m in [tree.DecisionTreeClassifier(random_state=0),
          en.BaggingClassifier(random_state=0),
          en.RandomForestClassifier(random_state=0),
          en.AdaBoostClassifier(random_state=0)]:
    cv = cross_val_score(m, X, y)
    print(f"{type(m).__name__:23s} 5-fold CV {cv.mean():.3f}")
