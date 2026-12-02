"""Data tables and given values of Problems 6-1 to 6-3; writes data/*.csv."""
import os, warnings, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
warnings.simplefilter('ignore')
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
print('== 6-1 wine')
w = load_wine(as_frame=True); df = w.frame.copy(); df.to_csv(os.path.join(D, 'wine.csv'), index=False)
cols = ['alcohol', 'flavanoids', 'color_intensity', 'proline', 'od280/od315_of_diluted_wines']
print(df.groupby('target')[cols].mean().round(2).to_string()); print(df.target.value_counts().sort_index().to_dict())
print(df[cols].std().round(2).to_dict())
Z = StandardScaler().fit_transform(df[['flavanoids', 'proline']]); print('wine 0 z:', Z[0].round(4), 'class', df.target[0])
print('wine 100 z:', Z[100].round(4), 'class', df.target[100])
x = Z[100]; y = -1  # class 1 vs "class 0" positive? use class 0 one-vs-rest: wine 100 is class 1 -> y=-1
wv = np.array([1.2, 0.9]); b = 0.3; a = 1e-4
m = y * (x @ wv + b); eta = a ** -0.25
print(f'given w={wv}, b={b}: score {x@wv+b:.4f} m={m:.4f} hinge {max(0,1-m):.4f}')
print('after step (optimal t=1, alpha 1e-4):', ((1 - eta * a) * wv + (eta * y * x if m <= 1 else 0)).round(4), b + (eta * y if m <= 1 else 0))
for al in [1e-4, 1e-2]:
    t0 = al ** -0.75; print(f'alpha {al}: eta at t=1,100,10000:', [round(1/(al*(t0+t-1)), 4) for t in (1, 100, 10000)])
print('== 6-2 fair')
f = sm.datasets.fair.load_pandas().data.copy(); f['any'] = (f.affairs > 0).astype(int); f.to_csv(os.path.join(D, 'fair.csv'), index=False)
print('n', len(f), 'share any', f['any'].mean().round(4))
print(f.groupby('any')[['rate_marriage', 'age', 'yrs_married', 'children', 'religious', 'educ']].mean().round(2).to_string())
print(f.groupby('any').size().to_dict())
for s in [-1.5, 0.0, 0.6]:
    print(f'score {s}: logistic p = {1/(1+np.exp(-s)):.4f}, modified huber p = {(np.clip(s,-1,1)+1)/2:.4f}')
print('adaptive eta0=0.01 after k reductions:', [0.01 / 5 ** k for k in range(4)])
print('== 6-3 anes96')
e = sm.datasets.anes96.load_pandas().data.copy(); e.to_csv(os.path.join(D, 'anes96.csv'), index=False)
c3 = ['selfLR', 'ClinLR', 'DoleLR', 'PID', 'age', 'educ', 'income', 'TVnews', 'logpopul']
print(e.groupby('vote')[c3].mean().round(2).to_string()); print(e.vote.value_counts().to_dict())
Ze = StandardScaler().fit_transform(e[['selfLR', 'PID']]); print('voter 0 z:', Ze[0].round(4), 'vote', e.vote[0])
x = Ze[0]; y = 1 if e.vote[0] == 1 else -1; wv = np.array([0.2, 0.3]); C = 0.02
m = y * x @ wv; l = max(0, 1 - m); q = x @ x
print(f'given w={wv}: m={m:.4f} loss={l:.4f} |x|^2={q:.4f} PA tau={l/q:.4f} PA-I tau={min(C,l/q):.4f} PA-II tau={l/(q+1/(2*C)):.4f}')
for nm, tau in [('PA', l / q), ('PA-I', min(C, l / q)), ('PA-II', l / (q + 1 / (2 * C)))]:
    wn = wv + tau * y * x; print(f'  {nm}: w = {wn.round(4)}, new margin {y*x@wn:.4f}')
print('== 6-3 extra')
print('PA-I cap active for C <', round(l / q, 4), '; PA-II half step at C =', round(1 / (2 * q), 4))
print('training size', int(round(0.75 * len(e))), 'eta at t=708 (alpha 1e-4):', round(1 / (1e-4 * (1e-4 ** -0.75 + 708 - 1)), 4), ' at t=2*708:', round(1 / (1e-4 * (1e-4 ** -0.75 + 2 * 708 - 1)), 4))
from sklearn.model_selection import train_test_split
print('train size check', len(train_test_split(e, test_size=0.25, stratify=e.vote, random_state=0)[0]))
tau2 = l / (q + 1 / (2 * C)); print('PA-II check: loss after step', round(1 - y * x @ (wv + tau2 * y * x), 4), ' tau/(2C) =', round(tau2 / (2 * C), 4))
