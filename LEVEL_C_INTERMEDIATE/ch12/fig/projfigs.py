"""Sidebar figures of Problems 12-1 to 12-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from sklearn.datasets import load_wine
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 12-1 wine: two features of the first stumps, by cultivar (data only)
W = load_wine(); X, y = W.data, W.target
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for k, c, mk in [(0, NAVY, 'o'), (1, GREEN, 's'), (2, RED, '^')]:
    ax.plot(X[y == k, 12], X[y == k, 6], mk, ms=2.0, color=c, mec='none', label='cultivar %d' % (k + 1))
ax.legend(fontsize=5.2, handlelength=1.0, loc='upper left'); sty(ax, 'proline', 'flavanoids')
fin(fig, 'pj1.png')
# ---- 12-2 fair: share of wives with affairs by the rating of the marriage (data only)
F = sm.datasets.fair.load_pandas().data; t = (F.affairs > 0).astype(int)
g = t.groupby(F.rate_marriage).agg(['mean', 'size'])
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.bar(g.index, g['mean'], color=BLUE, width=0.6)
for r_, (m_, n_) in g.iterrows(): ax.text(r_, m_ + 0.02, '%d' % n_, ha='center', fontsize=5.4)
ax.set_ylim(0, 1.0); sty(ax, 'rating of the marriage', 'share with affairs')
fin(fig, 'pj2.png')
# ---- 12-3 Engel: the data, with the five households of the table marked (data only)
E = sm.datasets.engel.load_pandas().data; xi = E.income.values; yf = E.foodexp.values
idx = [0, 50, 100, 150, 200]
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.plot(xi, yf, 'o', ms=1.8, color=OR, mec='none')
ax.plot(xi[idx], yf[idx], 'o', ms=3.2, mfc='none', mec=NAVY, mew=0.7)
sty(ax, 'income (Belgian francs)', 'food expenditure')
fin(fig, 'pj3.png')
print('ok')
