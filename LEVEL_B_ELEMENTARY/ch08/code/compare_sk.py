"""Our classes against scikit-learn: six messages and the digits."""
import numpy as np
import sklearn.naive_bayes as sk
from sklearn.datasets import load_digits
from models import MultinomialNB, BernoulliNB, ComplementNB
from categorical import CategoricalNB

X = np.array([[0, 2, 0], [1, 1, 0], [2, 0, 0],
              [1, 0, 1], [2, 1, 0], [0, 0, 2]])     # game vote rain
y = ['politics'] * 2 + ['sport'] * 3 + ['weather']
D, t = load_digits(return_X_y=True)                  # pixels 0..16
for name, kw in [('MultinomialNB', dict(alpha=0.5)),
                 ('BernoulliNB', dict(binarize=7)),
                 ('ComplementNB', dict(norm=True)),
                 ('CategoricalNB', dict(min_categories=17))]:
    ours, theirs = globals()[name], getattr(sk, name)
    p = ours().fit(X, y).predict_proba([[1, 2, 1]])
    q = theirs().fit(X, y).predict_proba([[1, 2, 1]])
    a, b = ours(**kw).fit(D, t), theirs(**kw).fit(D, t)
    d = np.abs(a.predict_log_proba(D) - b.predict_log_proba(D))
    same = (a.predict(D) == b.predict(D)).all()
    print(f'{name:13s} z: {p.round(4)} diff {abs(p - q).max():.0e}')
    print(f'{"":13s} digits: same labels {same}, diff {d.max():.0e}')
