"""Data tables and checks of Problems 5-1 to 5-3 (every part)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
DATA = os.path.join(HERE, '..', 'data')
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn import cluster
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score as ari
from kmtools import kmeans_plusplus, sqdist
from mbstep import minibatch_step
from bisecting import BisectingKMeans
print('================ 5-1')
bc = load_breast_cancer(); cols = ['mean radius', 'mean texture', 'mean concave points']
F = StandardScaler().fit_transform(pd.DataFrame(bc.data, columns=bc.feature_names)[cols])
rng = np.random.RandomState(13); n, K, b = len(F), 2, 4
C = kmeans_plusplus(F, 2, rng)[0]; N = np.zeros(2); seen = 0
for t in range(5):
    B = F[rng.choice(n, b)]
    seen = 0 if seen + b >= 10 * K or min(N) == 0 else seen + b
    minibatch_step(B, C, N, rng, seen == 0, 0.01)
idx = rng.choice(n, b)
C2, Bt = C.round(2), F[idx].round(2)
T = pd.DataFrame(np.vstack([C2, Bt]), columns=['radius', 'texture', 'concave'])
T.insert(0, 'row', ['center 1', 'center 2'] + [f'tumor {i}' for i in idx]); T['count / diagnosis'] = list(N.astype(int)) + [bc.target_names[bc.target[i]] for i in idx]
T.to_csv(os.path.join(DATA, 'p5_1_tumors.csv'), index=False); print(T.to_string(index=False))
d = sqdist(Bt, C2); print('(a) d2', d.round(4).tolist(), 'lab', d.argmin(1) + 1, 'J_B', d.min(1).sum().round(4))
Cc, Nc = C2.copy(), N.copy(); Jb = minibatch_step(Bt, Cc, Nc, None, False, 0.01)
print('(b) new centers', Cc.round(4).tolist(), 'N', Nc, 'J', round(Jb, 4))
lab = d.argmin(1)
for k in (0, 1):
    c = C2[k].copy(); Nk = N[k]
    for i in np.where(lab == k)[0]:
        Nk += 1; c = c + (Bt[i] - c) / Nk; print('   seq k', k + 1, 'rate 1/%d' % Nk, c.round(4))
print('(b) low test 0.01*max', 0.01 * Nc.max())
Xb = StandardScaler().fit_transform(bc.data); yb = bc.target
print('(c) n_steps max b=16', 100 * n // 16, 'alpha', round(min(32 / (n + 1), 1), 4), 'b=64', 100 * n // 64, round(min(128 / (n + 1), 1), 4))
for bb in [16, 64, 256, 569]:
    ms = [cluster.MiniBatchKMeans(2, batch_size=bb, random_state=s).fit(Xb) for s in range(10)]
    J = [m.inertia_ for m in ms]; A = [ari(yb, m.labels_) for m in ms]; st = [m.n_steps_ for m in ms]
    print('(d) b', bb, 'J %.1f (%.1f-%.1f)' % (np.mean(J), min(J), max(J)), 'ARI %.3f' % np.mean(A), 'steps', np.mean(st), 'dists', np.mean(st) * bb * 2)
ms = [cluster.KMeans(2, random_state=s).fit(Xb) for s in range(10)]
print('(d) KMeans J %.1f' % np.mean([m.inertia_ for m in ms]), 'ARI %.3f' % np.mean([ari(yb, m.labels_) for m in ms]), 'iter', np.mean([m.n_iter_ for m in ms]))
for r in [0.0, 0.01, 0.2]:
    ms = [cluster.MiniBatchKMeans(8, batch_size=16, reassignment_ratio=r, random_state=s).fit(Xb) for s in range(10)]
    print('(e) K=8 b=16 ratio', r, 'J %.1f' % np.mean([m.inertia_ for m in ms]), 'min size', np.mean([np.bincount(m.labels_, minlength=8).min() for m in ms]))
print('================ 5-2')
sc = sm.datasets.statecrime.load_pandas().data
Z = StandardScaler().fit_transform(sc)
m = cluster.BisectingKMeans(2, random_state=0).fit(Z)
rows = []
for k in (0, 1):
    s_ = m.labels_ == k; mk = Z[s_].mean(0); rows.append([k + 1, s_.sum(), ((Z[s_] - mk) ** 2).sum()] + list(mk))
T2 = pd.DataFrame(rows, columns=['cluster', 'n', 'SSE'] + list(sc.columns)).round(3)
T2.to_csv(os.path.join(DATA, 'p5_2_states.csv'), index=False); print(T2.to_string(index=False))
print('  states c1', list(sc.index[m.labels_ == 0].str.strip()))
n1, n2 = T2.n; dm = ((T2.iloc[0, 3:].values - T2.iloc[1, 3:].values) ** 2).sum()
print('(a) |m1-m2|^2 from table', round(dm, 3), 'Delta', round(n1 * n2 / (n1 + n2) * dm, 3), 'SSE sum', T2.SSE.sum(), 'total', round(T2.SSE.sum() + n1 * n2 / (n1 + n2) * dm, 3), 'np', 51 * 7)
for st in ['biggest_inertia', 'largest_cluster']:
    out = []
    for KK in range(2, 7):
        mm = cluster.BisectingKMeans(KK, random_state=0, bisecting_strategy=st).fit(Z); out.append(round(mm.inertia_, 2))
    print('(b)', st, out)
from scipy.cluster.hierarchy import linkage, fcluster
Zl = linkage(Z, 'ward'); h = Zl[:, 2]
print('(b) KMeans', [round(cluster.KMeans(KK, n_init=10, random_state=0).fit(Z).inertia_, 2) for KK in range(2, 7)],
      'Ward', [round((h[:51 - KK] ** 2 / 2).sum(), 2) for KK in range(2, 7)])
for KK in (4,):
    mm = cluster.BisectingKMeans(KK, random_state=0).fit(Z)
    near = sqdist(Z, mm.cluster_centers_).argmin(1); print('(c) K=4 not nearest', (near != mm.labels_).sum(), list(sc.index[near != mm.labels_].str.strip()), 'sizes', np.bincount(mm.labels_))
    kk = cluster.KMeans(KK, init=mm.cluster_centers_, n_init=1).fit(Z)
    print('(c) polished', round(mm.inertia_, 2), '->', round(kk.inertia_, 2), 'iter', kk.n_iter_, 'ARI', round(ari(mm.labels_, kk.labels_), 3))
    lw = fcluster(Zl, KK, 'maxclust'); print('(d) ARI bis-ward', round(ari(mm.labels_, lw), 3), 'bis-km', round(ari(mm.labels_, cluster.KMeans(KK, n_init=10, random_state=0).fit(Z).labels_), 3))
for s in range(5):
    a = BisectingKMeans(4, random_state=s).fit(Z); k2 = cluster.BisectingKMeans(4, random_state=s).fit(Z)
    print('(e) own==sk seed', s, np.array_equal(a.labels_, k2.labels_), round(a.inertia_, 2))
print('================ 5-3')
Dd = load_diabetes(scaled=False, as_frame=True).frame
six = Dd[['bmi', 's5']].iloc[[0, 1, 3, 4, 7, 8]]
six.index = list('ABCDEF'); six.to_csv(os.path.join(DATA, 'p5_3_patients.csv')); print(six)
P6 = six.values
d2 = ((P6 - P6[0]) ** 2).sum(1); S = np.cumsum(d2)
print('(a) D2', d2.round(4), 'S', S.round(4), 'p', (d2 / S[-1]).round(4))
u = np.array([0.30, 0.90]) * S[-1]; cand = np.searchsorted(S, u); print('(b) u*S', u.round(4), 'cand', cand)
for c in cand:
    Dc = np.minimum(d2, ((P6 - P6[c]) ** 2).sum(1)); print('   phi', c, Dc.round(4), Dc.sum().round(4))
print('(b) L K=2', 2 + int(np.log(2)), 'K=4', 2 + int(np.log(4)), 'K=8', 2 + int(np.log(8)), 'K=20', 2 + int(np.log(20)))
Xd = StandardScaler().fit_transform(load_diabetes().data)
def pot(C): return sqdist(Xd, C).min(1).sum()
for L in [1, None]:
    v = [pot(cluster.kmeans_plusplus(Xd, 4, random_state=s, n_local_trials=L)[0]) for s in range(100)]
    print('(c) seeding L', L, 'mean %.1f sd %.1f min %.1f max %.1f' % (np.mean(v), np.std(v), min(v), max(v)))
rr = []
for s in range(100):
    r = np.random.RandomState(s); rr.append(pot(Xd[r.choice(len(Xd), 4, replace=False)]))
print('(c) random seeding mean %.1f sd %.1f' % (np.mean(rr), np.std(rr)))
for init in ['k-means++', 'random']:
    v = [cluster.KMeans(4, init=init, n_init=1, random_state=s).fit(Xd) for s in range(100)]
    J = np.array([m.inertia_ for m in v]); print('(d)', init, 'J mean %.2f min %.2f' % (J.mean(), J.min()), 'share within 0.1%% of best %.2f' % np.mean(J <= J.min() * 1.001), 'iter', np.mean([m.n_iter_ for m in v]))
eq = [np.array_equal(kmeans_plusplus(Xd, 4, np.random.RandomState(s))[1], cluster.kmeans_plusplus(Xd, 4, random_state=s)[1]) for s in range(50)]
print('(e) own==sk', sum(eq), 'of 50')
