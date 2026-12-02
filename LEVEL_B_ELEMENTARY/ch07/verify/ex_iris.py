# Iris: one softmax model against three one-versus-rest models.
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {"softmax": LogisticRegression(),
          "one-vs-rest": OneVsRestClassifier(LogisticRegression())}
for cols, what in [(slice(2, 4), "petals"), (slice(0, 4), "all 4")]:
    for name, est in models.items():
        m = make_pipeline(StandardScaler(), est)
        r = cross_validate(m, X[:, cols], y, cv=cv,
                           scoring=("accuracy", "neg_log_loss"))
        print(f"{what:6} {name:11} accuracy",
              f"{r['test_accuracy'].mean():.3f}  log loss",
              f"{-r['test_neg_log_loss'].mean():.3f}")

m = make_pipeline(StandardScaler(), LogisticRegression())
m.fit(X[:, 2:4], y)
print("flower 71 petals", X[70, 2:4], "P =",
      m.predict_proba(X[70:71, 2:4]).round(3))
