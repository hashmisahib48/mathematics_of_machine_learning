"""Checks every number of the worked examples of Section 5.4."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import numpy as np
from kmtools import sqdist
from mbstep import minibatch_step
from bisecting import two_means
X = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [8, 0], [10, 6], [12, 0]], float)
print('mean', X.mean(0).round(4), 'SST', ((X - X.mean(0)) ** 2).sum().round(4))
# Example 5.4-1
d2 = sqdist(X, X[[0]])[:, 0]; S = np.cumsum(d2)
print('D2', d2, 'S', S, 'p', (d2 / d2.sum()).round(4))
print('L', 2 + int(np.log(2)), 'L(K=10)', 2 + int(np.log(10)))
u = np.array([0.5, 0.75]) * d2.sum(); cand = np.searchsorted(S, u); print('u*S', u, 'cand', cand + 1)
for c in cand:
    D = np.minimum(d2, sqdist(X, X[[c]])[:, 0]); print(' cand', c + 1, 'phi', D.sum(), D)
# Example 5.4-2
C = X[[0, 6]].copy(); N = np.zeros(2)
for B in ([3, 4, 5], [0, 1, 6]):
    Bx = X[B]; print('batch', [b + 1 for b in B], 'd2', sqdist(Bx, C).round(3).tolist())
    J = minibatch_step(Bx, C, N, None, False, 0.01); print('  J_B', J, 'mean', J / 3, 'C', C.round(4).tolist(), 'N', N)
print('alpha', min(2 * 3 / 8, 1))
g = -2 * ((X[0] - [2, 2]) + (X[1] - [2, 2])); print('grad c1', g, 'step', np.array([2, 2]) - g / 6)
c = np.array([2., 2.]); c = c + (X[0] - c) / 2; print('seq1', c); c = c + (X[1] - c) / 3; print('seq2', c.round(4))
# Example 5.4-3
lab, C, sse = two_means(X, X[[1, 4]]); print('split1', lab, C, sse)
A, B = X[lab == 0], X[lab == 1]
print('Ward', len(A) * len(B) / 7 * ((A.mean(0) - B.mean(0)) ** 2).sum())
labB, CB, sseB = two_means(B, X[[4, 5]]); print('splitB', labB, CB, sseB, 'gain', sse[1] - sum(sseB), 'J', sse[0] + sum(sseB))
labA, CA, sseA = two_means(A, X[[0, 1]]); print('splitA', labA, CA, sseA, 'gain', sse[0] - sum(sseA), 'J', sse[1] + sum(sseA))
