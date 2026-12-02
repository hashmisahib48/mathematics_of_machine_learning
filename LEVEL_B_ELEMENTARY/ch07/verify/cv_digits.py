"""Choice of C for the digits by LogisticRegressionCV (Section 7.7 text)."""
import warnings, inspect
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import log_loss
print(inspect.signature(LogisticRegressionCV))
X, y = load_digits(return_X_y=True); X = X / 16.0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    m = LogisticRegressionCV(Cs=np.logspace(-2, 3, 11), cv=cv, scoring='neg_log_loss', max_iter=5000, l1_ratios=(0.0,)).fit(Xtr, ytr)
    print([str(x.message)[:120] for x in w])
print('C_', m.C_, 'test acc', round(m.score(Xte, yte), 4), 'test logloss', round(log_loss(yte, m.predict_proba(Xte)), 4))
for C in (0.01, 0.1, 1, 10, 100, 1000):
    r = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
    print('C', C, 'acc', round(r.score(Xte, yte), 4), 'logloss', round(log_loss(yte, r.predict_proba(Xte)), 4), 'max|w|', round(np.abs(r.coef_).max(), 2))
