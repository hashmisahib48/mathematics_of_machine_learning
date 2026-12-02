"""Data tables, given values and checks for Problems 8-1 to 8-3; writes the tables to ../data."""
import os, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.datasets import load_digits
import sklearn.naive_bayes as S
from sklearn.model_selection import train_test_split
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
X, y = load_digits(return_X_y=True)
# ---- Problem 8-1: per-class table
Nc = np.array([X[y == c].sum() for c in range(10)])
tab = pd.DataFrame({'digit': range(10), 'images': np.bincount(y), 'mean_ink': [X[y == c].sum(1).mean().round(1) for c in range(10)],
                    'N_c': Nc.astype(int), 'N_c_pix27': [int(X[y == c][:, 27].sum()) for c in range(10)], 'N_c_pix36': [int(X[y == c][:, 36].sum()) for c in range(10)]})
B = (X > 7) * 1
tab['D_c_pix27'] = [int(B[y == c][:, 27].sum()) for c in range(10)]; tab['D_c_pix36'] = [int(B[y == c][:, 36].sum()) for c in range(10)]
print(tab.to_string(index=False)); tab.to_csv(os.path.join(D, 'digits_counts.csv'), index=False)
print('mean inked pixels per image at t = 7:', round(B.sum(1).mean(), 1))
print('pixel 27 = row 3, col 3; pixel 36 = row 4, col 4 (from 0)')
m = S.MultinomialNB().fit(X, y)
for c in (0, 1):
    print('theta digit', c, 'pix27, pix36 alpha=1:', np.exp(m.feature_log_prob_[c, [27, 36]]).round(5),
          ' by formula', ((tab.N_c_pix27[c] + 1) / (Nc[c] + 64)).round(5), ((tab.N_c_pix36[c] + 1) / (Nc[c] + 64)).round(5))
# ---- Problem 8-2: binarized at t = 7
B = (X > 7) * 1
tb = pd.DataFrame({'digit': range(10), 'images': np.bincount(y), 'mean_on': [B[y == c].sum(1).mean().round(1) for c in range(10)],
                   'D_c_pix27': [int(B[y == c][:, 27].sum()) for c in range(10)], 'D_c_pix36': [int(B[y == c][:, 36].sum()) for c in range(10)]})
print(tb.to_string(index=False))
mb = S.BernoulliNB(binarize=7).fit(X, y)
th = np.exp(mb.feature_log_prob_); neg = np.log(1 - th).sum(1)
print('Bernoulli t=7 absent-term sums sum_j ln(1-theta_cj):', neg.round(2))
print('theta pix36 digits 0,1:', th[[0, 1], 36].round(4), ' ln(1-theta):', np.log(1 - th[[0, 1], 36]).round(4))
print('share of pixels never on in class (D=0):', [(int((mb.feature_count_[c] == 0).sum())) for c in range(10)])
# ---- Problem 8-3: fair
f = sm.datasets.fair.load_pandas().data; f['had_affair'] = (f.affairs > 0).astype(int)
ct = pd.crosstab(f.rate_marriage.astype(int), f.had_affair); ct.columns = ['no', 'yes']
cr = pd.crosstab(f.religious.astype(int), f.had_affair); cr.columns = ['no', 'yes']
print(ct); print(cr); print('totals', f.had_affair.value_counts().to_dict(), len(f))
pd.concat([ct.assign(feature='rate_marriage'), cr.assign(feature='religious')]).rename_axis('code').reset_index().to_csv(os.path.join(D, 'fair_tables.csv'), index=False)
# hand check for part (b): rate_marriage=5, religious=4 with the two features, whole data, alpha = 1
n = f.had_affair.value_counts().sort_index().values
t1 = (ct.loc[5].values + 1) / (n + 5); t2 = (cr.loc[4].values + 1) / (n + 4)
L = np.log(n / n.sum()) + np.log(t1) + np.log(t2); P = np.exp(L - np.logaddexp(*L))
print('theta rate=5', t1.round(4), 'theta rel=4', t2.round(4), 'L', L.round(4), 'posterior', P.round(4))
Xf = np.c_[f.rate_marriage - 1, f.religious - 1].astype(int)
print('sklearn two features', S.CategoricalNB().fit(Xf, f.had_affair).predict_proba([[4, 3]]).round(4))
# part (i): add children (6 categories), childless woman, rating 5, religiousness 4
ch = pd.crosstab(f.children, f.had_affair); print('children=0 counts (no, yes):', ch.iloc[0].values.tolist())
t3 = (ch.iloc[0].values + 1) / (n + 6); L3 = L + np.log(t3); print('theta children=0', t3.round(4), 'posterior', np.exp(L3 - np.logaddexp(*L3)).round(4))
Xf3 = np.c_[f.rate_marriage - 1, f.religious - 1, pd.factorize(f.children, sort=True)[0]].astype(int)
print('sklearn three features', S.CategoricalNB().fit(Xf3, f.had_affair).predict_proba([[4, 3, 0]]).round(4))
# force_alpha with alpha = 0
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore'); m0 = S.MultinomialNB(alpha=0).fit(X, y)
print('alpha=0 gives zeros:', bool(np.isneginf(m0.feature_log_prob_).any()), ' equals N/N_c where positive:', np.allclose(np.exp(m0.feature_log_prob_), m0.feature_count_ / m0.feature_count_.sum(1, keepdims=True)))
# part (k): rating 1, religiousness 1, one child (counts given in the text)
print('rating1', ct.loc[1].values.tolist(), 'relig1', cr.loc[1].values.tolist(), 'children1', ch.iloc[1].values.tolist())
Lk = np.log(n / n.sum()) + np.log((ct.loc[1].values + 1) / (n + 5)) + np.log((cr.loc[1].values + 1) / (n + 4)) + np.log((ch.iloc[1].values + 1) / (n + 6))
print('part (k) log joints', Lk.round(4), 'posterior', np.exp(Lk - np.logaddexp(*Lk)).round(4), ' sklearn', S.CategoricalNB().fit(Xf3, f.had_affair).predict_proba([[0, 0, 1]]).round(4))
