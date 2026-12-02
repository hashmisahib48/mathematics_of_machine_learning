"""Checks that the parts added to Problems 7-1 (h, i), 7-2 (g, h) and 7-3 (h, i) can be done."""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'data')
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from softmax_reg import SoftmaxRegression
warnings.simplefilter('ignore')
t = np.array([-0.784, -0.397, -0.795, -1.332, 0.558, 1.089, 1.661])
p = np.exp(t - t.max()); p /= p.sum(); print('7-1(h) expected class', round((np.arange(7) * p).sum(), 3), 'argmax', p.argmax())
a = pd.read_csv(os.path.join(D, 'anes96.csv')); F = ['logpopul', 'selfLR', 'age', 'educ', 'income']
m = LogisticRegression().fit(StandardScaler().fit_transform(a[F]), a.PID.astype(int))
d = m.coef_[6] - m.coef_[0]; print('7-1(i)', dict(zip(F, d.round(3))))
mc = pd.read_csv(os.path.join(D, 'modechoice.csv')); print('7-2(g) ln4', round(np.log(4), 4))
f9 = ['hinc', 'psize', 'gc_air', 'gc_train', 'gc_bus', 'gc_car', 'ttme_air', 'ttme_train', 'ttme_bus']
Z = StandardScaler().fit_transform(mc[f9]); y = mc['mode'].values
g = SoftmaxRegression(solver='gd', eta=0.5, max_iter=100000, tol=1e-6).fit(Z, y); l = SoftmaxRegression(tol=1e-6).fit(Z, y)
print('7-2(h) gd', g.n_iter_, 'lbfgs', l.n_iter_, 'max|dW|', f'{np.abs(g.coef_ - l.coef_).max():.1e}')
t = np.array([-1.734, -0.866, 0.107, 1.059, 1.435]); p = np.exp(t - t.max()); p /= p.sum()
e = p - np.eye(5)[2]; print('7-3(h) p - y', e.round(4), 'sum', round(e.sum(), 10) + 0.0)
fa = pd.read_csv(os.path.join(D, 'fair.csv')); Zf = StandardScaler().fit_transform(fa.drop(columns='rate_marriage'))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
r = LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=cv, scoring='neg_log_loss', l1_ratios=(0.0,)).fit(Zf, fa.rate_marriage.astype(int))
print('7-3(i) C_', r.C_[0])
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import cross_val_score
m2 = LogisticRegression().fit(Z, y); t1 = m2.decision_function(Z[:1])[0]
print('7-2(i) P first traveler', m2.predict_proba(Z[:1]).round(4), 'air-car log-odds', round(t1[0] - t1[3], 4))
yf = fa.rate_marriage.astype(int)
for nm, est in [('softmax', LogisticRegression()), ('ovr', OneVsRestClassifier(LogisticRegression()))]:
    print('7-3(j)', nm, round(-cross_val_score(est, Zf, yf, cv=cv, scoring='neg_log_loss').mean(), 4))
