"""Sidebar figures of Problems 4-1 to 4-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from scipy.cluster.hierarchy import linkage, dendrogram, set_link_color_palette
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.preprocessing import StandardScaler
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 4-1: murder against poverty, six states marked
df = sm.datasets.statecrime.load_pandas().data; df.index = df.index.str.strip()
Z = StandardScaler().fit_transform(df); col = list(df.columns)
S = {'Louisiana': 'LA', 'Mississippi': 'MS', 'Nevada': 'NV', 'New Hampshire': 'NH', 'Utah': 'UT', 'Vermont': 'VT', 'District of Columbia': 'DC'}
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
mu, po = Z[:, col.index('murder')], Z[:, col.index('poverty')]
ax.plot(po, mu, 'o', ms=2.2, color='#AAAAAA', mec='none')
off = {'UT': (-0.1, -0.55), 'VT': (0.15, 0.1), 'NH': (-0.2, 0.25), 'NV': (0.12, 0.1)}
for s, a in S.items():
    k = list(df.index).index(s); ax.plot(po[k], mu[k], 'o', ms=3.2, color=RED if a == 'DC' else BLUE, mec='none')
    dx, dy = off.get(a, (0.12, 0.12)); ax.text(po[k] + dx, mu[k] + dy, a, fontsize=5.8, color=NAVY)
sty(ax, 'poverty (standardized)', 'murder (standardized)'); ax.set_xlim(-2.2, 3.2)
fin(fig, 'pj1.png')
# ---- 4-2: inertia of the Ward cuts and of k-means
Xw, yw = load_wine(return_X_y=True); A = StandardScaler().fit_transform(Xw); h = linkage(A, 'ward')[:, 2]
Ks = np.arange(1, 11); n = len(A)
JW = [(h[:n - K]**2 / 2).sum() for K in Ks]; JK = [KMeans(K, n_init=10, random_state=0).fit(A).inertia_ for K in Ks]
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.plot(Ks, JW, 'o-', ms=2.6, lw=1.0, color=BLUE, label='Ward cut, $J_K$')
ax.plot(Ks, JK, 's--', ms=2.4, lw=0.9, color=OR, label='k-means')
sty(ax, 'number of clusters $K$', 'inertia'); ax.set_xticks(Ks); ax.legend(fontsize=5.8, handlelength=1.6)
fin(fig, 'pj2.png')
# ---- 4-3: dendrogram of the 30 breast cancer features, distance 1 - |r|
bc = load_breast_cancer(); Dc = 1 - np.abs(np.corrcoef(bc.data.T))
L = linkage(squareform(Dc, checks=False), 'average')
set_link_color_palette([BLUE, OR, GREEN, RED, PUR, TEAL, MAG])
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
dendrogram(L, ax=ax, no_labels=True, color_threshold=0.2, above_threshold_color='#888888'); ax.set_xlabel('the 30 features', fontsize=7)
ax.axhline(0.2, color=GREY, lw=0.6, ls='--')
ax.tick_params(axis='y', labelsize=6.3, length=2.2); ax.tick_params(axis='x', length=0, pad=0.8); ax.set_ylabel('height, $1-|r|$', fontsize=7)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fin(fig, 'pj3.png')
print('ok')
