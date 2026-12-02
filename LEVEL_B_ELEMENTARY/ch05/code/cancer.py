# Breast cancer: separable training data with a very small margin
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from perceptron import Perceptron
from bound import radius_margin

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
sc = StandardScaler().fit(Xtr)
Str, Ste = sc.transform(Xtr), sc.transform(Xte)
R, gamma, u = radius_margin(Str, ytr)
print(f"R = {R:.2f}  gamma = {gamma:.4f}  bound = {(R/gamma)**2:,.0f}")
ours = Perceptron(max_iter=5000).fit(Str, ytr)
print(f"ours: {ours.n_iter_} epochs, {sum(ours.mistakes_)} mistakes,"
      f" test {ours.score(Ste, yte):.3f}")
models = {f"seed {s}": SkPerceptron(random_state=s) for s in range(3)}
models["averaged"] = SGDClassifier(
    loss="perceptron", penalty=None, learning_rate="constant",
    eta0=1.0, average=True, random_state=0)
models["logistic"] = LogisticRegression()
for name, m in models.items():
    m.fit(Str, ytr)
    print(f"{name:9s} train {m.score(Str, ytr):.3f}"
          f"  test {m.score(Ste, yte):.3f}")
