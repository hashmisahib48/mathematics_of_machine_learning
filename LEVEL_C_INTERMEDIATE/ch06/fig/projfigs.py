"""Sidebar figures of Problems 6-1 to 6-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import Ellipse
import statsmodels.api as sm
from sklearn.mixture import GaussianMixture as G
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
def ell(ax, m, S, c):
    w, V = np.linalg.eigh(S); ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    for k in (1, 2): ax.add_patch(Ellipse(m, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fc='none', ec=c, lw=0.8, alpha=1 if k == 1 else 0.55))
# ---- 6-1 Nile
d = sm.datasets.nile.load_pandas().data; yr, x = d.year.values, d.volume.values
fig, ax = plt.subplots(figsize=(2.05, 1.5), dpi=300)
ax.plot(yr, x, color='#AAAAAA', lw=0.6); ax.scatter(yr, x, s=5, c=BLUE, zorder=3, lw=0)
ax.axvline(1898.5, color=RED, lw=0.7, ls='--'); ax.text(1900.5, 1330, '1898', fontsize=6, color=RED)
sty(ax, 'year', 'flow ($10^8$ m$^3$)'); ax.set_ylim(420, 1420)
fin(fig, 'pj1.png')
# ---- 6-2 breast cancer
bc = load_breast_cancer(); fn = list(bc.feature_names)
A = np.c_[bc.data[:, fn.index('worst radius')], 100 * bc.data[:, fn.index('worst concave points')]]
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for t, c, lab in [(0, RED, 'malignant'), (1, BLUE, 'benign')]:
    ax.plot(*A[bc.target == t].T, 'o', ms=1.3, color=c, mec='none', alpha=0.7, label=lab)
sty(ax, 'worst radius', '100 × worst concave points'); ax.legend(fontsize=5.6, handlelength=1, markerscale=2.5, loc='lower right')
fin(fig, 'pj2.png')
# ---- 6-3 digits 0, 3, 4
dg = load_digits(); s = np.isin(dg.target, [0, 3, 4]); Z = PCA(2, random_state=0).fit_transform(dg.data[s]); yd = dg.target[s]
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for t, c in [(0, BLUE), (3, GREEN), (4, OR)]:
    ax.plot(*Z[yd == t].T, 'o', ms=1.3, color=c, mec='none', alpha=0.8, label=f'digit {t}')
sty(ax, '$z_1$', '$z_2$'); ax.legend(fontsize=5.6, handlelength=1, markerscale=2.5, loc='lower left')
fin(fig, 'pj3.png')
print('ok')
