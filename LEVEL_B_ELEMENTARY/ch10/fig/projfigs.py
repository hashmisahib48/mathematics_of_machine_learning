"""Sidebar figures of Problems 10-1 to 10-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from matplotlib.patches import Circle
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.neighbors import NearestCentroid, RadiusNeighborsRegressor
from sklearn.preprocessing import StandardScaler
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- breast cancer: standardized deviations of the malignant centroid
bc = load_breast_cancer(); Z = StandardScaler().fit_transform(bc.data); y = bc.target
d = NearestCentroid().fit(Z, y).deviations_[0]
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.bar(range(30), d, color=[RED if v > 0 else BLUE for v in d], width=0.7)
for t in (4, 10): ax.axhline(t, color=GREY, lw=0.5, ls=':')
for j0, nm in [(0, 'mean'), (10, 'error'), (20, 'worst')]: ax.text(j0 + 4.5, 13.6, nm, fontsize=5.6, ha='center', color=GREY)
for j0 in (9.5, 19.5): ax.axvline(j0, color=GREY, lw=0.4)
ax.set_ylim(-2, 15); ax.set_xlim(-0.8, 29.8)
sty(ax, 'feature index $j$', r'$d_{\mathrm{malignant},\,j}$')
fin(fig, 'pj1.png')
# ---- engel
e = pd.read_csv(os.path.join(D, 'engel.csv')); x, f = e.income.values, e.foodexp.values
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.plot(x, f, 'o', ms=1.8, color=GREY, mec='none')
g = np.linspace(300, 5000, 900)
for r, c in [(100, BLUE), (400, RED)]:
    p = RadiusNeighborsRegressor(radius=r).fit(x[:, None], f).predict(g[:, None])
    ax.plot(g, p, color=c, lw=0.9, label=f'$r={r}$')
sty(ax, 'income', 'food expenditure'); ax.legend(fontsize=5.6, loc='upper left', handlelength=1.2)
fin(fig, 'pj2.png')
# ---- iris petals
ir = load_iris(); P = ir.data[:, 2:]; yi = ir.target
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for k, (c, mk) in enumerate(zip([BLUE, OR, RED], ['o', 's', '^'])):
    ax.plot(P[yi == k, 0], P[yi == k, 1], mk, ms=2.0, color=c, alpha=0.7, mec='none')
    med = np.median(P[yi == k], 0); ax.plot(*med, mk, ms=7, mfc='none', mec=c, mew=1.2)
q = np.array([4.9, 1.6]); ax.add_patch(Circle(q, 0.3, fill=False, ec=NAVY, lw=0.7, ls='--')); ax.plot(*q, '*', ms=6, color=NAVY)
ax.plot(3.0, 2.5, 'x', ms=5, color=NAVY, mew=1.0)
ax.set_aspect('equal'); ax.set_xlim(0.5, 7.2); ax.set_ylim(-0.1, 2.8); sty(ax, 'petal length (cm)', 'petal width (cm)')
fin(fig, 'pj3.png')
print('ok')
