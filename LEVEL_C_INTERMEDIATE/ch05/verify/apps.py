"""Numbers of Section 5.7: distance counts, wine, macrodata."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import numpy as np, pandas as pd
import kmtools, minibatch, bisecting
from sklearn import cluster
from sklearn.datasets import load_digits, load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score as ari
import statsmodels.api as sm
CNT = [0]
_sq = kmtools.sqdist
def counted(X, C):
    CNT[0] += X.shape[0] * C.shape[0]; return _sq(X, C)
import mbstep, twomeans
kmtools.sqdist = minibatch.sqdist = mbstep.sqdist = twomeans.sqdist = counted
X, y = load_digits(return_X_y=True); n = len(X)
print('digits n', n)
rows = []
for s in range(10):
    k = cluster.KMeans(10, random_state=s).fit(X)
    rows.append(('KMeans', s, k.inertia_, n * 10 * k.n_iter_ + n * (1 + 4 * 9), k.n_iter_))
    for b in (1024, 100):
        CNT[0] = 0; m = minibatch.MiniBatchKMeans(10, batch_size=b, random_state=s).fit(X)
        rows.append((f'MB{b}', s, m.inertia_, CNT[0], m.n_steps_))
    CNT[0] = 0; m = bisecting.BisectingKMeans(10, random_state=s).fit(X)
    rows.append(('Bis', s, m.inertia_, CNT[0], 0))
R = pd.DataFrame(rows, columns=['m', 's', 'J', 'dist', 'it'])
print(R.groupby('m')[['J', 'dist', 'it']].mean().round(1))
R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'digits_cost.csv'), index=False)
kmtools.sqdist = minibatch.sqdist = mbstep.sqdist = twomeans.sqdist = _sq
for s in range(3):
    m = cluster.BisectingKMeans(10, random_state=s).fit(X)
    near = ((X[:, None, :] - m.cluster_centers_[None]) ** 2).sum(2).argmin(1)
    k = cluster.KMeans(10, init=m.cluster_centers_, n_init=1).fit(X)
    print('bis seed', s, 'predict==labels', (m.predict(X) == m.labels_).all(), 'not nearest', (near != m.labels_).sum(),
          'polish J', round(m.inertia_), '->', round(k.inertia_), 'iter', k.n_iter_, 'ARI', round(ari(y, m.labels_), 3), '->', round(ari(y, k.labels_), 3))
# wine
W, yw = load_wine(return_X_y=True); Z = StandardScaler().fit_transform(W)
for nm, mk in [('km', lambda s: cluster.KMeans(3, random_state=s)),
               ('mb32', lambda s: cluster.MiniBatchKMeans(3, batch_size=32, random_state=s)),
               ('bi', lambda s: cluster.BisectingKMeans(3, random_state=s)),
               ('bil', lambda s: cluster.BisectingKMeans(3, random_state=s, bisecting_strategy='largest_cluster'))]:
    ms = [mk(s).fit(Z) for s in range(10)]
    J = [m.inertia_ for m in ms]; A = [ari(yw, m.labels_) for m in ms]
    print('wine', nm, 'J mean %.1f min %.1f max %.1f' % (np.mean(J), min(J), max(J)), 'ARI mean %.3f min %.3f max %.3f' % (np.mean(A), min(A), max(A)))
m = cluster.BisectingKMeans(3, random_state=0).fit(Z); print('wine bis s0 sizes', np.bincount(m.labels_), round(m.inertia_, 1))
k = cluster.KMeans(3, init=m.cluster_centers_, n_init=1).fit(Z); print('wine polished', round(k.inertia_, 1), round(ari(yw, k.labels_), 3), k.n_iter_)
# macrodata
d = sm.datasets.macrodata.load_pandas().data
g = 400 * np.log(d.realgdp).diff()
D = pd.DataFrame({'growth': g, 'infl': d.infl, 'unemp': d.unemp, 'tbilrate': d.tbilrate}).iloc[1:]
yr = (d.year + (d.quarter - 1) / 4).iloc[1:]
print('macro n', len(D)); print(D.describe().round(2))
Zm = StandardScaler().fit_transform(D)
for st in ['biggest_inertia', 'largest_cluster']:
    for K in [2, 3, 4]:
        m = cluster.BisectingKMeans(K, random_state=0, bisecting_strategy=st).fit(Zm)
        print(st, K, round(m.inertia_, 1), np.bincount(m.labels_))
        if K == 4:
            for c in range(4):
                sel = m.labels_ == c
                print('   ', c, sel.sum(), D[sel].mean().round(2).tolist(), yr[sel].min(), yr[sel].max())
for s in range(5):
    print('macro seed', s, [round(cluster.BisectingKMeans(4, random_state=s, bisecting_strategy=st).fit(Zm).inertia_, 1) for st in ['biggest_inertia', 'largest_cluster']])
print('macro km4', round(cluster.KMeans(4, n_init=10, random_state=0).fit(Zm).inertia_, 1))
# partial_fit on the digits in chunks
from sklearn.cluster import MiniBatchKMeans as MBK
for s in range(3):
    rr = np.random.RandomState(s); order = rr.permutation(n)
    m = MBK(10, random_state=s)
    for ch in np.array_split(order, 18): m.partial_fit(X[ch])
    J = ((X - m.cluster_centers_[m.predict(X)]) ** 2).sum()
    print('partial_fit seed', s, 'steps', m.n_steps_, 'J', round(J), 'ARI', round(ari(y, m.predict(X)), 3))
# macro cluster means K=4 biggest_inertia
m = cluster.BisectingKMeans(4, random_state=0).fit(Zm)
T = D.groupby(m.labels_).mean().round(2); T['n'] = np.bincount(m.labels_); T['from'] = pd.Series(yr.values).groupby(m.labels_).min().values; T['to'] = pd.Series(yr.values).groupby(m.labels_).max().values
print(T)
