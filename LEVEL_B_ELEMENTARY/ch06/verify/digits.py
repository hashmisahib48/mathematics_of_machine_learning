import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
X, y = load_digits(return_X_y=True)
Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.25,
                                  stratify=y, random_state=0)
runs = {loss: dict(loss=loss) for loss in ["hinge", "log_loss",
        "modified_huber", "squared_hinge", "perceptron"]}
runs["PA-I"] = dict(learning_rate="pa1", eta0=0.1, penalty=None)
fits = {}
print("loss            test acc  epochs  coef_ shape")
for name, kw in runs.items():
    m = make_pipeline(StandardScaler(),
                      SGDClassifier(random_state=0, **kw)).fit(Xa, ya)
    c = m[-1]; fits[name] = m
    print(f"{name:15s} {m.score(Xt, yt):8.3f} {c.n_iter_:7d}",
          f"  {c.coef_.shape}")
for i in [0, 1]:
    for name in ["log_loss", "modified_huber"]:
        P = fits[name].predict_proba(Xt[i:i + 1])[0]
        top = np.argsort(-P, kind="stable")[:3]
        print(f"{name:15s} test {i} (a {yt[i]}):",
              " ".join(f"{k}:{P[k]:.3f}" for k in top))
