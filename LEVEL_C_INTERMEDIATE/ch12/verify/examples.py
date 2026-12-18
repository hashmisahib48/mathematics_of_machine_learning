"""Worked examples of Chapter 12 (and the introductory example), checked by script and against scikit-learn."""
import numpy as np, warnings
from fractions import Fraction as Fr
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.dummy import DummyRegressor
np.set_printoptions(precision=4, suppress=True)
def stumps(x, y, w, classes):
    """all stumps x <= t -> left class, else right class; weighted error"""
    out = []
    for t in (x[:-1] + x[1:]) / 2:
        for a in classes:
            for b in classes:
                if a == b: continue
                h = np.where(x <= t, a, b); out.append((w[h != y].sum(), t, a, b))
    return sorted(out, key=lambda r: r[0])
print('=== Example 12.4-1 (and the intro): ten points, three rounds')
x = np.arange(1, 11.); y = np.array([1, 1, 1, -1, -1, -1, 1, 1, -1, -1])
w = np.ones(10) / 10; F = np.zeros(10); Z = []; A = []
for m in range(3):
    r = stumps(x, y, w, [1, -1]); e, t, a, b = r[0]
    print(' round', m + 1, 'best', r[0], 'next', r[1][0])
    h = np.where(x <= t, a, b); al = 0.5 * np.log((1 - e) / e); A.append(al)
    print('  eps', e, Fr(e).limit_denominator(100), 'alpha', al, 'wrong at x =', x[h != y])
    F += al * h; ww = w * np.exp(-al * y * h); Z.append(ww.sum()); print('  Z', ww.sum(), '2sqrt(e(1-e))', 2 * np.sqrt(e * (1 - e)))
    w = ww / ww.sum(); print('  new weights', [str(Fr(v).limit_denominator(1000)) for v in w], 'wrong weight sum', w[h != y].sum())
    print('  F', F, 'train errors', np.sum(np.sign(F) != y), 'exp-loss mean', np.mean(np.exp(-y * F)), 'prod Z', np.prod(Z))
print(' bound prod 2sqrt', np.prod(Z), 'alphas', A, 'distinct F values', sorted(set(np.round(F, 4))))
c = AdaBoostClassifier(n_estimators=3, random_state=0).fit(x[:, None], y)
print(' sklearn thresholds', [e_.tree_.threshold[0] for e_ in c.estimators_], 'weights', c.estimator_weights_, '= 2 alpha', 2 * np.array(A))
print(' sklearn errors', c.estimator_errors_, 'pred', c.predict(x[:, None]), 'decision', c.decision_function(x[:, None]))
print(' F at x=1, 4, 7, 9:', F[[0, 3, 6, 8]])
print(' single stump best error 0.2; gamma', 0.5 - np.array([0.2, 3 / 16, 5 / 26]), 'exp(-2 sum g^2)', np.exp(-2 * np.sum((0.5 - np.array([0.2, 3 / 16, 5 / 26])) ** 2)))
print('=== Example 12.4-2: SAMME, three classes, nine points')
x = np.arange(1, 10.); y = np.array(list('AAABBBBCC')); cl = ['A', 'B', 'C']; K = 3
for lr, M in [(1.0, 3), (0.5, 2)]:
    w = np.ones(9) / 9; votes = np.zeros((9, 3))
    for m in range(M):
        r = stumps(x, y, w, cl); e, t, a, b = r[0]; h = np.where(x <= t, a, b)
        print(' lr', lr, 'round', m + 1, 'best', r[0], 'second', r[1], 'eps', Fr(e).limit_denominator(100))
        al = lr * (np.log((1 - e) / e) + np.log(K - 1)); print('  alpha', al, 'exp(alpha)', np.exp(al))
        for k, cc in enumerate(cl): votes[:, k] += al * (h == cc)
        w = w * np.exp(al * (h != y)); w /= w.sum(); print('  weights', [str(Fr(v).limit_denominator(1000)) for v in w])
        print('  votes', votes[[0, 3, 7]], 'vote pred', np.array(cl)[votes.argmax(1)], 'errors', np.sum(np.array(cl)[votes.argmax(1)] != y))
    c = AdaBoostClassifier(n_estimators=M, learning_rate=lr, random_state=0).fit(x[:, None], y)
    print(' sklearn thr', [e_.tree_.threshold[0] for e_ in c.estimators_], 'w', c.estimator_weights_, 'err', c.estimator_errors_, 'pred', c.predict(x[:, None]))
    print(' sklearn decision rows x=1,4,8', c.decision_function(x[[0, 3, 7], None]))
print(' alpha for eps=1/2, K=3:', np.log(1) + np.log(2), ' K=2 limit eps', 0.5, ' K=3 limit', 2 / 3)
print('=== Example 12.4-3: AdaBoost.R2, one weight update and a weighted median')
yv = np.array([3., 5, 4, 8, 6]); pv = np.array([3.5, 4., 4., 6., 6.5]); w = np.ones(5) / 5
for loss in ['linear', 'square', 'exponential']:
    e = np.abs(pv - yv); L = e / e.max()
    if loss == 'square': L = L ** 2
    if loss == 'exponential': L = 1 - np.exp(-L)
    Lb = (w * L).sum(); beta = Lb / (1 - Lb); al = np.log(1 / beta); wn = w * beta ** (1 - L)
    print(' ', loss, 'e', e, 'L', L, 'Lbar', Lb, 'beta', beta, 'alpha', al, 'new w', wn, 'normalized', wn / wn.sum())
print(' linear beta^(1-L)', (2 / 3) ** (1 - np.array([0.25, 0.5, 0, 1, 0.25])), 'sum', ((2 / 3) ** (1 - np.array([0.25, 0.5, 0, 1, 0.25]))).sum())
P = np.array([3.0, 1.0, 2.0]); W = np.array([0.9, 0.7, 0.6])
r = AdaBoostRegressor().fit(np.arange(6.)[:, None], np.arange(6.))
r.estimators_ = [DummyRegressor(strategy='constant', constant=v).fit([[0]], [v]) for v in P]; r.estimator_weights_ = W
print(' weighted median sklearn', r.predict([[0.]]), 'weighted mean', (P * W).sum() / W.sum())
for Wt in [np.array([0.9, 0.4, 0.6]), np.array([1.6, 0.7, 0.6])]:
    r.estimator_weights_ = Wt; print('  weights', Wt, '->', r.predict([[0.]]))
