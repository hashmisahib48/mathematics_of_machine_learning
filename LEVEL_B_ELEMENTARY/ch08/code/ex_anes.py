"""CategoricalNB on the 1996 American National Election Study."""
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import roc_auc_score

d = sm.datasets.anes96.load_pandas().data
cols = ['PID', 'selfLR', 'ClinLR', 'DoleLR', 'educ', 'TVnews']
X = d[cols].astype(int).values
X[:, 1:5] -= 1                    # codes 1..7 become categories 0..6
y = d['vote'].astype(int).values  # 0 Clinton, 1 Dole
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      random_state=0, stratify=y)
print('test share voting Dole:', yte.mean().round(3))
K = np.array([7, 7, 7, 7, 7, 8])  # categories per feature, K_j
for k in [1, 2, 4, 6]:
    m = CategoricalNB(min_categories=K[:k]).fit(Xtr[:, :k], ytr)
    p = m.predict_proba(Xte[:, :k])[:, 1]
    print(f'{k} features: accuracy {m.score(Xte[:, :k], yte):.3f},'
          f' AUC {roc_auc_score(yte, p):.3f}')
th = np.exp(m.feature_log_prob_[0])           # P(PID = k | class)
print('P(PID | Clinton):', th[0].round(3))
print('P(PID | Dole):   ', th[1].round(3))
z = [[3, 3, 2, 5, 4, 7]]   # independent, moderate, ..., TV news daily
print('voter z: P(Dole | z) =', m.predict_proba(z)[0, 1].round(3))
