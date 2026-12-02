"""Section 8.7: how extreme are the CategoricalNB posteriors of Listing 8.5?"""
import numpy as np, statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
d = sm.datasets.anes96.load_pandas().data
cols = ['PID', 'selfLR', 'ClinLR', 'DoleLR', 'educ', 'TVnews']
X = d[cols].astype(int).values; X[:, 1:5] -= 1
y = d['vote'].astype(int).values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
K = np.array([7, 7, 7, 7, 7, 8])
for k in (1, 6):
    p = CategoricalNB(min_categories=K[:k]).fit(Xtr[:, :k], ytr).predict_proba(Xte[:, :k])[:, 1]
    ext = (p < 0.05) | (p > 0.95); lo = p < 0.05; hi = p > 0.95
    print(f'{k} features: test n {len(p)}, outside [0.05, 0.95]: {ext.sum()}; '
          f'below 0.05: {lo.sum()} mean p {p[lo].mean():.3f} share Dole {yte[lo].mean():.3f} ({yte[lo].sum()}); '
          f'above 0.95: {hi.sum()} mean p {p[hi].mean():.3f} share Dole {yte[hi].mean():.3f}')
