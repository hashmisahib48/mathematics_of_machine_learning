"""Data files and every number printed in the Problems of Chapter 3."""
import os, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold
warnings.simplefilter('ignore'); pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
cu = sm.datasets.copper.load_pandas().data
sc = sm.datasets.scotland.load_pandas().data.drop(columns='COUTAX_FEMALEUNEMP')
st = sm.datasets.statecrime.load_pandas().data.drop(columns='violent')
cu.to_csv(os.path.join(D, 'copper.csv'), index=False); sc.to_csv(os.path.join(D, 'scotland.csv'), index=False)
st.to_csv(os.path.join(D, 'statecrime.csv'))
def given(name, d, tgt):
    Xd = d.drop(columns=tgt); y = d[tgt].values; X = StandardScaler().fit_transform(Xd); n = len(y)
    c = (X - X.mean(0)).T @ (y - y.mean()) / n
    print('==', name, 'n', n, 'ybar', round(y.mean(), 4), 's_j', ((X - X.mean(0)) ** 2).sum(0) / n)
    for k, v in zip(Xd.columns, c): print(f'   c[{k}] = {v:.4f}')
    print('   alpha_max', round(np.abs(c).max(), 4), 'first', Xd.columns[np.abs(c).argmax()])
    print('   corr\n', pd.DataFrame(np.corrcoef(np.c_[Xd.values, y].T), index=list(Xd.columns) + [tgt], columns=list(Xd.columns) + [tgt]).round(2))
    print('   summary\n', d.describe().T[['mean', 'std', 'min', 'max']].round(2))
    return X, y, c
X, y, c = given('copper', cu, 'WORLDCONSUMPTION')
print('   one-feature TIME at alpha 800:', round(c[4] - 800, 2))
X, y, c = given('scotland', sc, 'YES')
print('   one-feature MOR at alpha 3:', round(c[2] - 3, 4))
X, y, c = given('statecrime', st, 'murder')
a = np.abs(c).max() / 2; w = c[2] - a; print('   alpha', round(a, 4), 'w_single', round(w, 4))
R = np.corrcoef(X.T); print('   check others:', [(k, round(c[j] - R[j, 2] * w, 4)) for j, k in enumerate(st.columns[1:]) if j != 2])
m = Lasso(alpha=a).fit(X, y); print('   sklearn at alpha', round(a, 4), m.coef_.round(4))
print('   DC', st.loc['District of Columbia'].to_dict())
cols = list(st.columns[1:])
for j, k in enumerate(cols):
    if j == 2: continue
    al = [(R[j, 2] * c[2] - c[j]) / (R[j, 2] - g) for g in (1, -1)]
    print('   (g) enters at alpha', k, [round(v, 4) for v in al if 0 < v < c[2]])
from sklearn.linear_model import lasso_path
A, C, _ = lasso_path(X - X.mean(0), y - y.mean(), alphas=[0.78, 0.776], tol=1e-12, max_iter=10**6)
print('   (g) lasso_path at 0.78 and 0.776:', C.round(4).T.tolist())
print('statecrime single SD (divisor n):', round(st.single.std(ddof=0), 4))
