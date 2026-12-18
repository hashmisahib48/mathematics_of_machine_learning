"""Sidebar figures of Problems 11-1 to 11-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeRegressor
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 11-1 wine: flavanoids and proline by cultivar, table wines ringed
W = load_wine(); X, y = W.data, W.target; f, p = X[:, 6], X[:, 12]
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
for k, (c, m) in enumerate([(BLUE, 'o'), (OR, 's'), (RED, '^')]):
    ax.plot(f[y == k], p[y == k], m, ms=2.2, color=c, mec='none', label='class %d' % k)
rows = [0, 40, 60, 100, 130, 170]
ax.plot(f[rows], p[rows], 'o', ms=5, mfc='none', mec=NAVY, mew=0.6)
ax.legend(fontsize=5.2, handlelength=1, loc='upper left'); sty(ax, 'flavanoids', 'proline')
fin(fig, 'pj1.png')
# ---- 11-2 anes96: share voting Dole by party identification
A = sm.datasets.anes96.load_pandas().data
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300); k = np.arange(7)
nk = np.array([np.sum(A.PID == v) for v in k]); dk = np.array([np.sum((A.PID == v) & (A.vote == 1)) for v in k])
ax.bar(k, nk - dk, color=BLUE, label='Clinton'); ax.bar(k, dk, bottom=nk - dk, color=RED, label='Dole')
ax.set_xticks(k); ax.legend(fontsize=5.2, handlelength=1, loc='upper center'); sty(ax, 'party identification PID', 'respondents')
fin(fig, 'pj2.png')
print('PID counts', nk, 'Dole', dk)
# ---- 11-3 Engel: food expenditure against income, one full tree
E = sm.datasets.engel.load_pandas().data; x, v = E.income.values, E.foodexp.values
g = np.linspace(x.min(), x.max(), 3000); t = DecisionTreeRegressor(random_state=0).fit(x[:, None], v)
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.plot(x, v, 'o', ms=1.8, color=OR, mec='none'); ax.plot(g, t.predict(g[:, None]), color=NAVY, lw=0.5)
sty(ax, 'income (Belgian francs)', 'food expenditure')
fin(fig, 'pj3.png')
print('ok')
