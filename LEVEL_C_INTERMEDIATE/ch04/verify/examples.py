"""Checks every number of Sections 4.1, 4.2 (slates) and 4.4."""
import numpy as np
from scipy.cluster.hierarchy import linkage, cophenet, fcluster
from scipy.spatial.distance import pdist, squareform
X = np.array([[0, 0], [1, 0], [2, 2], [4, 2], [5, 5]], float)
d = pdist(X); D = squareform(d)
print('distances\n', D.round(3)); print('squared\n', (D**2).round(0))
# single / complete step by step (LW)
for L, f in [('single', np.minimum), ('complete', np.maximum)]:
    print(L, 'D(k,{12}) k=3,4,5', f(D[0, 2:], D[1, 2:]).round(3))
    print(L, 'D({12},{34})', f(f(D[0, 2], D[1, 2]), f(D[0, 3], D[1, 3])).round(3), 'D(5,{34})', f(D[4, 2], D[4, 3]).round(3))
    print(L, 'D({12},5)', f(D[0, 4], D[1, 4]).round(3))
# LW form check for single: (a+b)/2 - |a-b|/2
a, b = D[0, 2], D[1, 2]; print('LW single', (a + b) / 2 - abs(a - b) / 2, 'complete', (a + b) / 2 + abs(a - b) / 2)
# average
print('average D({12},{34})', D[:2, 2:4].mean().round(4), 'D(5,{34})', D[4, 2:4].mean().round(4), 'D(5,{12})', D[4, :2].mean().round(4))
print('average D(5,{1234})', D[4, :4].mean().round(4))
# Ward: Delta = d^2/2 for singletons
De = D**2 / 2; print('Delta singletons\n', De)
def lw(dki, dkj, dij, ni, nj, nk): T = ni + nj + nk; return ((ni + nk) * dki + (nj + nk) * dkj - nk * dij) / T
print('Delta(k,{12}) k=3,4,5', [round(lw(De[0, k], De[1, k], De[0, 1], 1, 1, 1), 4) for k in (2, 3, 4)])
d3_12 = lw(De[0, 2], De[1, 2], De[0, 1], 1, 1, 1); d4_12 = lw(De[0, 3], De[1, 3], De[0, 1], 1, 1, 1); d5_12 = lw(De[0, 4], De[1, 4], De[0, 1], 1, 1, 1)
d12_34 = lw(d3_12, d4_12, De[2, 3], 1, 1, 2); d5_34 = lw(De[4, 2], De[4, 3], De[2, 3], 1, 1, 1)
print('Delta({12},{34})', d12_34, 'Delta(5,{34})', d5_34)
d12_345 = lw(d12_34, d5_12, d5_34, 2, 1, 2); print('Delta({12},{345})', d12_345)
cen = lambda I: X[I].mean(0)
def dsse(I, J): ni, nj = len(I), len(J); return ni * nj / (ni + nj) * ((cen(I) - cen(J))**2).sum()
print('direct', dsse([0, 1], [2, 3]), dsse([4], [2, 3]), dsse([0, 1], [2, 3, 4]), 'centroids', cen([0, 1]), cen([2, 3, 4]))
sse = lambda I: ((X[I] - cen(I))**2).sum()
print('SSE all', sse([0, 1, 2, 3, 4]), 'SSE {345}', sse([2, 3, 4]), 'SSE {12}', sse([0, 1]))
print('heights sqrt(2 Delta)', np.sqrt(2 * np.array([0.5, 2, d5_34, d12_345])).round(4))
print('inertia K=2', 0.5 + 2 + d5_34, 'K=3', 2.5)
for L in ['single', 'complete', 'average', 'ward']:
    Z = linkage(X, L); c, cd = cophenet(Z, d)
    print(L, 'coph', round(c, 4), 'c_ij', cd.round(3), 'K=2', fcluster(Z, 2, 'maxclust'))
# cophenetic correlation by hand for single
cd = cophenet(linkage(X, 'single'), d)[1]
print('means', d.mean().round(4), cd.mean().round(4), 'r', np.corrcoef(d, cd)[0, 1].round(4))
# slate: distances between two sets
A = np.array([[0, 0], [0, 2.]]); B = np.array([[3, 0], [5, 0.]]); P = np.linalg.norm(A[:, None] - B[None], axis=2)
print('sets', P.round(3), P.min(), P.max().round(3), P.mean().round(3), 'sum', P.sum().round(3))
mA, mB = A.mean(0), B.mean(0); w = 2 * 2 / 4 * ((mA - mB)**2).sum(); print('ward Delta', w, 'd_W', np.sqrt(2 * w).round(3), 'centroid dist', np.linalg.norm(mA - mB).round(3))
