"""Problem 8-3(h): a training set without the top category of a feature."""
import numpy as np, statsmodels.api as sm
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.model_selection import train_test_split
f = sm.datasets.fair.load_pandas().data; y = (f.affairs > 0).astype(int).values
X = OrdinalEncoder(dtype=int).fit_transform(f.iloc[:, :8]); K = X.max(0) + 1
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
for col, code, name in [(0, 0, 'rating 1 removed'), (4, 3, 'religiousness 4 removed')]:
    keep = Xtr[:, col] != code; t = Xte[Xte[:, col] == code][:1]
    for mc in (None, K):
        m = CategoricalNB(min_categories=mc).fit(Xtr[keep], ytr[keep])
        try: r = m.predict_proba(t).round(4)
        except IndexError: r = 'IndexError'
        print(name, 'min_categories', 'default' if mc is None else 'full', r)
