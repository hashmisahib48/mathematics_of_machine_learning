# Level A classifiers on the wine data, each in a pipeline.
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)          # 178 wines, 13 features
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
models = {"Dummy (most frequent)": DummyClassifier(),
          "k-NN, k = 5": KNeighborsClassifier(),
          "Logistic": LogisticRegression(),
          "Gaussian NB": GaussianNB(),
          "Tree, depth 3":
              DecisionTreeClassifier(max_depth=3, random_state=0)}
print(f"{'model':22s} {'5-fold CV':>9s} {'test':>6s}")
for name, est in models.items():
    pipe = make_pipeline(StandardScaler(), est)
    cv = cross_val_score(pipe, X_tr, y_tr, cv=5).mean()
    acc = pipe.fit(X_tr, y_tr).score(X_te, y_te)
    print(f"{name:22s} {cv:9.3f} {acc:6.3f}")
