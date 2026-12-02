# A first look at Level B estimators on the wine data.
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import linear_model as lm, discriminant_analysis as da
from sklearn import neighbors

W = load_wine(); X, y = W.data, W.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
models = [lm.Perceptron(), lm.SGDClassifier(random_state=0),
          lm.LogisticRegression(), da.LinearDiscriminantAnalysis(),
          da.QuadraticDiscriminantAnalysis(),
          neighbors.NearestCentroid()]
acc = [make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
       .score(X_te, y_te) for m in models]
print("test accuracies:", [round(v, 3) for v in acc])

S = StandardScaler().fit_transform(X)
w = lm.Lasso(alpha=0.05).fit(S[:, 1:], S[:, 0]).coef_
lda = da.LinearDiscriminantAnalysis().fit(S, y)
print("Lasso, zero weights of 12:", (w == 0).sum())
print("LDA, share of separation:",
      lda.explained_variance_ratio_.round(3))
for r in (2.5, 3.0):
    rn = neighbors.RadiusNeighborsClassifier(
        radius=r, outlier_label="most_frequent")
    pipe = make_pipeline(StandardScaler(), rn).fit(X_tr, y_tr)
    ball = rn.radius_neighbors(pipe[0].transform(X_te), r, False)
    empty = sum(len(b) == 0 for b in ball)
    print(f"radius {r}: accuracy {pipe.score(X_te, y_te):.3f},"
          f" test wines with no neighbor {empty}")
