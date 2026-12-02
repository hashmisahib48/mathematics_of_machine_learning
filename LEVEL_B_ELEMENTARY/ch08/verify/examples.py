"""Every number of Sections 8.1 and 8.4 (the six messages), checked against scikit-learn 1.9.1."""
import numpy as np
from fractions import Fraction as F
from scipy.special import logsumexp
import sklearn.naive_bayes as S
X = np.array([[0, 2, 0], [1, 1, 0], [2, 0, 0], [1, 0, 1], [2, 1, 0], [0, 0, 2]])
y = np.array(['politics'] * 2 + ['sport'] * 3 + ['weather'])
z = np.array([[1, 2, 1]]); C = ['politics', 'sport', 'weather']
Y = np.eye(3)[[C.index(c) for c in y]]
N = Y.T @ X; n = Y.sum(0); pri = n / n.sum()
print('N_cj =\n', N, '\nN_c =', N.sum(1), ' n_c =', n, ' priors', pri)
def show(name, L):
    L = np.asarray(L, float); m = L.max(); s = np.exp(L - m).sum(); lse = m + np.log(s)
    print(f'{name}: L =', L.round(4), ' max', round(m, 4), ' exp(L-max) =', np.exp(L - m).round(4), ' sum', round(s, 4),
          ' LSE', round(lse, 4), ' post', np.exp(L - lse).round(4))
# multinomial
th = (N + 1) / (N + 1).sum(1, keepdims=True)
print('multinomial theta (fractions):', [[str(F(int(a), int(b))) for a, b in zip(N[c] + 1, [(N[c] + 1).sum()] * 3)] for c in range(3)])
print('ln theta', np.log(th).round(4), 'ln prior', np.log(pri).round(4))
Lm = np.log(pri) + z @ np.log(th).T; show('multinomial', Lm[0])
print('  per-term P:', np.log(pri[0]).round(4), (z[0] * np.log(th[0])).round(4))
for c in range(3): print('  ', C[c], 'ln prior', round(np.log(pri[c]), 4), 'terms', (z[0] * np.log(th[c])).round(4), 'L', round(Lm[0, c], 4))
# Bernoulli
B = (X > 0) * 1.; D = Y.T @ B; tb = (D + 1) / (n[:, None] + 2)
print('D_cj =\n', D, '\nbernoulli theta', tb.round(4))
zb = (z > 0) * 1.
Lb = np.log(pri) + zb @ np.log(tb).T + (1 - zb) @ np.log(1 - tb).T; show('bernoulli', Lb[0])
for c in range(3): print('  ', C[c], 'ln theta', np.log(tb[c]).round(4), 'sum', round(np.log(tb[c]).sum(), 4), 'L', round(Lb[0, c], 4))
# absent-feature form: z' = (1,0,0) (only game)
z2 = np.array([[1, 0, 0]])
Lb2 = np.log(pri) + np.log(1 - tb).sum(1) + z2 @ np.log(tb / (1 - tb)).T
print('  absent-term sum ln(1-theta):', np.log(1 - tb).sum(1).round(4), ' ln odds game', np.log(tb[:, 0] / (1 - tb[:, 0])).round(4))
show('bernoulli z=(1,0,0)', Lb2[0]); show('multinomial z=(1,0,0)', (np.log(pri) + z2 @ np.log(th).T)[0])
# complement
comp = N.sum(0) + 1 - N; tt = comp / comp.sum(1, keepdims=True)
print('complement counts', comp, 'sums', comp.sum(1)); w = -np.log(tt); print('w', w.round(4))
sc = z @ w.T; show('complement', sc[0])
lg = np.log(tt); wn = lg / lg.sum(1, keepdims=True); print('norm weights', wn.round(4), ' scores', (z @ wn.T).round(4)); show('complement norm', (z @ wn.T)[0])
# multinomial with uniform prior, for the two-class remark
# categorical
Lk = np.log(pri).copy(); tk = []
for j in range(3):
    cnt = np.array([[np.sum(X[y == c, j] == v) for v in range(3)] for c in C]) + 1.; tk.append(cnt / cnt.sum(1, keepdims=True))
    print('feature', j, 'smoothed counts\n', cnt, ' theta at z', (cnt[:, z[0, j]] / cnt.sum(1)).round(4)); Lk += np.log(cnt[:, z[0, j]] / cnt.sum(1))
show('categorical', Lk)
for c in range(3): print('  ', C[c], 'product', round(np.prod([tk[j][c, z[0, j]] for j in range(3)]), 5), 'x prior', round(pri[c] * np.prod([tk[j][c, z[0, j]] for j in range(3)]), 5))
# scikit-learn
for nm, m in [('MultinomialNB', S.MultinomialNB()), ('BernoulliNB', S.BernoulliNB()), ('ComplementNB', S.ComplementNB()),
              ('ComplementNB norm', S.ComplementNB(norm=True)), ('CategoricalNB', S.CategoricalNB())]:
    m.fit(X, y); print('sklearn', nm, m.predict(z)[0], m.predict_proba(z).round(4), 'jll', m.predict_joint_log_proba(z).round(4))
# smoothing curve for the weather class (Figure 8.2-1)
for a in [0, 0.01, 0.1, 0.5, 1, 10, 100]:
    print('alpha', a, 'theta_W', ((N[2] + a) / (N[2].sum() + 3 * a)).round(4))
# underflow
print('exp(-745)=', np.exp(-745.0), ' exp(-746)=', np.exp(-746.0))
