"""Sidebar figures of Problems 6-1 to 6-3 (real data)."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
warnings.simplefilter('ignore')
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- wine
w = pd.read_csv(os.path.join(D, 'wine.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.9), dpi=300)
for k, (c, mk) in enumerate([(BLUE, 'o'), (OR, 's'), (RED, '^')]):
    q = w[w.target == k]; a.plot(q.flavanoids, q.proline, mk, ms=2.2, color=c, label=f'class {k}')
sty(a, 'flavanoids', 'proline'); a.legend(fontsize=5.6, loc='upper left', handlelength=1)
for k, c in enumerate([BLUE, OR, RED]):
    q = w[w.target == k]; b.hist(q.color_intensity, bins=np.arange(1, 14, 0.75), color=c, alpha=0.55)
sty(b, 'color intensity', 'wines')
fin(fig, 'pj1.png')
# ---- fair
f = pd.read_csv(os.path.join(D, 'fair.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.8), dpi=300)
g = f.groupby('rate_marriage')['any']; a.bar(g.mean().index, g.mean().values, color=BLUE, width=0.6)
for x0, v, n in zip(g.mean().index, g.mean().values, g.size().values): a.text(x0, v + 0.02, str(n), ha='center', fontsize=5.5)
a.set_ylim(0, 0.9); sty(a, 'rating of marriage (1 very poor, 5 very good)', 'share with affairs')
g = f.groupby('yrs_married')['any']; b.plot(g.mean().index, g.mean().values, 'o-', color=OR, ms=2.5, lw=1)
b.set_ylim(0, 0.6); sty(b, 'years married', 'share with affairs')
fin(fig, 'pj2.png')
# ---- anes96
e = pd.read_csv(os.path.join(D, 'anes96.csv'))
rng = np.random.default_rng(0)
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.9), dpi=300)
for v, c, nm in [(0, BLUE, 'Clinton'), (1, RED, 'Dole')]:
    q = e[e.vote == v]; a.plot(q.selfLR + rng.uniform(-.3, .3, len(q)), q.PID + rng.uniform(-.3, .3, len(q)), 'o', ms=1.2, color=c, alpha=0.6, label=nm)
sty(a, 'self-placement (1 to 7)', 'party identification'); a.legend(fontsize=5.6, loc='upper left', markerscale=2.5, handlelength=0.8)
g = e.groupby('PID')['vote'].mean(); b.bar(g.index, g.values, color=RED, width=0.6)
sty(b, 'party identification (0 to 6)', 'share for Dole'); b.set_ylim(0, 1)
fin(fig, 'pj3.png')
print('ok')
