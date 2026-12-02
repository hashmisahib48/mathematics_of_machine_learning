"""Wine cultivars: LDA as a projection and as a classifier."""
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
lda = LinearDiscriminantAnalysis().fit(X, y)
Z = lda.transform(X)                       # 178 x 2
print("ratio", lda.explained_variance_ratio_.round(4), Z.shape)
for k in range(3):
    print("class", k, "mean in (z1, z2)", Z[y == k].mean(0).round(2))

cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {"LDA": LinearDiscriminantAnalysis(),
          "QDA": QuadraticDiscriminantAnalysis(),
          "GaussianNB": GaussianNB(),
          "logistic": make_pipeline(StandardScaler(),
                                    LogisticRegression())}
for name, m in models.items():
    r = cross_validate(m, X, y, cv=cv,
                       scoring=["accuracy", "neg_log_loss"])
    print(f"{name:10s} accuracy {r['test_accuracy'].mean():.3f}",
          f" log loss {-r['test_neg_log_loss'].mean():.3f}")
