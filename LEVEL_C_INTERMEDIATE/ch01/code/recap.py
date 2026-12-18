# Level B methods on the wine data, each in a pipeline.
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer
from sklearn import linear_model as lm, discriminant_analysis as da
from sklearn.naive_bayes import CategoricalNB
from sklearn import neighbors as nb

X, y = load_wine(return_X_y=True)          # 178 wines, 13 features
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
bins = KBinsDiscretizer(n_bins=4, encode="ordinal")  # quartiles
for est in [lm.Perceptron(random_state=0),
            lm.SGDClassifier(random_state=0), lm.LogisticRegression(),
            [bins, CategoricalNB()], da.LinearDiscriminantAnalysis(),
            da.QuadraticDiscriminantAnalysis(), nb.NearestCentroid(),
            nb.RadiusNeighborsClassifier(
                3.0, outlier_label="most_frequent")]:
    pipe = make_pipeline(*(est if type(est) is list
                           else [StandardScaler(), est]))
    cv = cross_val_score(pipe, X_tr, y_tr).mean()   # 5 folds
    acc = pipe.fit(X_tr, y_tr).score(X_te, y_te)
    print(f"{type(pipe[-1]).__name__:29s} CV {cv:.3f} test {acc:.3f}")

a, Z = X[:, 0], X[:, 1:]                   # alcohol from the other 12
Z_tr, Z_te, a_tr, a_te = train_test_split(Z, a, test_size=0.25,
                                          random_state=0)
for est in [lm.LinearRegression(), lm.Lasso(alpha=0.05),
            lm.ElasticNet(alpha=0.05, l1_ratio=0.5)]:
    pipe = make_pipeline(StandardScaler(), est).fit(Z_tr, a_tr)
    w, r2 = est.coef_, pipe.score(Z_te, a_te)
    print(f"{type(est).__name__:16s} test R2 {r2:.3f}"
          f"  zeros {(w == 0).sum():2d}  sum|w| {abs(w).sum():.3f}")
