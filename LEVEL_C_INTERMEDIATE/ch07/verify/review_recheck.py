"""Independent recomputation of the hand numbers of Chapter 7 (review)."""
import itertools, numpy as np, pandas as pd, statsmodels.api as sm
from fractions import Fraction as F
from sklearn import cluster
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import euclidean_distances
from sklearn.datasets import load_breast_cancer, load_iris, load_digits
from sklearn.preprocessing import StandardScaler
import sys; sys.path.insert(0, '../code')
from affprop import AffinityPropagation as OwnAP

# 12 points, pure python distances
P = [(0,0),(1,0),(0,1),(1,1),(2,0),(3,0),(4,0),(5,0),(6,0),(5,1),(6,1),(3,2)]
d2 = lambda a, b: (a[0]-b[0])**2 + (a[1]-b[1])**2
n = [sum(d2(a, b) <= 2.25 for b in P) for a in P]; print('n_i', n)
d4 = [sorted(d2(a, b) for b in P)[3] ** 0.5 for a in P]; print('d4', [round(x, 3) for x in d4])
allsq = [-d2(a, b) for a in P for b in P]; print('median 12-pt sim', np.median(allsq))
# radius edge included for each algorithm
Xe = np.array([[0.], [1.], [2.]])
for alg in ['ball_tree', 'kd_tree', 'brute']:
    print(alg, cluster.DBSCAN(eps=1.0, min_samples=3, algorithm=alg).fit(Xe).core_sample_indices_)
# Example 7.4-3 by fractions
x = [0, 1, 3, 8, 9, 10]
S = [[F(-(a-b)**2) for b in x] for a in x]
flat = sorted(v for r in S for v in r); p = (flat[17] + flat[18]) / 2; print('p', p)
off = sorted(S[i][k] for i in range(6) for k in range(6) if i != k); print('off-diag median', (off[14]+off[15])/2)
for i in range(6): S[i][i] = p
A = [[F(0)]*6 for _ in range(6)]; R = [[F(0)]*6 for _ in range(6)]
def it(R, A, lam=F(1, 2)):
    Rn = [[S[i][k] - max(A[i][j] + S[i][j] for j in range(6) if j != k) for k in range(6)] for i in range(6)]
    R = [[lam*R[i][k] + (1-lam)*Rn[i][k] for k in range(6)] for i in range(6)]
    An = [[None]*6 for _ in range(6)]
    for k in range(6):
        for i in range(6):
            if i == k: An[i][k] = sum(max(0, R[j][k]) for j in range(6) if j != k)
            else: An[i][k] = min(0, R[k][k] + sum(max(0, R[j][k]) for j in range(6) if j not in (i, k)))
    A2 = [[lam*A[i][k] + (1-lam)*An[i][k] for k in range(6)] for i in range(6)]
    return R, A2, Rn, An
for t in range(1, 25):
    R, A, Rn, An = it(R, A)
    ev = [R[k][k] + A[k][k] for k in range(6)]
    if t == 1:
        print('rnew row1', [str(v) for v in Rn[0]]); print('r row1', [str(v) for v in R[0]])
        print('col2 r', [str(R[i][1]) for i in range(6)])
        print('anew col2', [str(An[i][1]) for i in range(6)], 'a col2', [str(A[i][1]) for i in range(6)])
    print(t, 'pos', [k+1 for k in range(6) if ev[k] > 0], 'ev2', float(ev[1]))
# bit equality of own affinity matrix with sklearn's
for nm, X in [('iris', StandardScaler().fit_transform(load_iris().data)), ('digits', load_digits().data)]:
    q = (X*X).sum(1); D = np.maximum(-2*X@X.T + q[:, None] + q[None, :], 0); np.fill_diagonal(D, 0)
    print(nm, 'bit-equal affinity', np.array_equal(-D, -euclidean_distances(X, squared=True)))
# Problem 7-1 counts include the point itself?
bc = load_breast_cancer(); Fz = StandardScaler().fit_transform(bc.data[:, [0, 7]])
print(list(bc.feature_names[[0, 7]]), 'malig', (bc.target == 0).sum())
Dz = np.sqrt(((Fz[:, None]-Fz[None])**2).sum(-1)); sel = [172, 17, 22, 430, 257, 351]
print('n incl self', (Dz[sel] <= 0.3).sum(1))
# Problem 7-2 standardization and median pair
sc = sm.datasets.statecrime.load_pandas().data; print(sc.columns.tolist(), sc.shape)
st = ['Vermont', 'New Hampshire', 'Mississippi', 'Louisiana', 'Ohio']
Z = (sc[['murder', 'poverty']] - sc[['murder', 'poverty']].mean()) / sc[['murder', 'poverty']].std(ddof=0)
Zt = Z.loc[st].values.round(2); print(Zt)
pairs = {(a, b): -((Zt[i]-Zt[j])**2).sum() for (i, a), (j, b) in itertools.combinations(enumerate(st), 2)}
vals = sorted(list(pairs.values()) + [0]*5); print('median', vals[12], [k for k, v in pairs.items() if abs(v - vals[12]) < 1e-12])
# Problem 7-3
e = sm.datasets.engel.load_pandas().data; L = np.log10(e.values); print('engel', e.shape, L.mean(0).round(4), L.std(0).round(4))
Ze = (L - L.mean(0)) / L.std(0); k5 = NearestNeighbors(n_neighbors=5).fit(Ze).kneighbors(Ze)[0][:, -1]
o = np.argsort(-k5)[:6]; print('top d5', o+1, k5[o].round(4))
print('138,59 z', Ze[137].round(3), Ze[58].round(3), np.linalg.norm(Ze[137]-Ze[58]).round(3))
# macrodata labels
d = sm.datasets.macrodata.load_pandas().data; print('macro', d.shape, d.year.iloc[0], d.quarter.iloc[0], d.year.iloc[-1], d.quarter.iloc[-1])
