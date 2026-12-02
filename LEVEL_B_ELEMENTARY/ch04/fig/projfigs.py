"""Sidebar figures of Problems 4-1 to 4-3 (real data)."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import enet_path
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- Grunfeld
g = pd.read_csv(os.path.join(D, 'grunfeld.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.8), dpi=300)
cm = plt.get_cmap('tab20')
for k, (f, q) in enumerate(g.groupby('firm')): a.loglog(q.value, q.invest, 'o', ms=1.8, color=cm(k % 20))
sty(a, 'market value', 'gross investment')
X = np.column_stack([g[['value', 'capital']].values, pd.get_dummies(g.firm, dtype=float).values]); Z = StandardScaler().fit_transform(X)
al, c, _ = enet_path(Z, g.invest.values - g.invest.mean(), l1_ratio=0.5, alphas=100)
for j in range(c.shape[0]): b.plot(al, c[j], color=(RED if j == 0 else (BLUE if j == 1 else '#9AA5B4')), lw=1.1 if j < 2 else 0.7)
b.set_xscale('log'); b.invert_xaxis(); b.axhline(0, color=GREY, lw=0.4); sty(b, r'$\alpha$', 'weight')
b.text(0.03, 0.92, 'value', color=RED, fontsize=6.3, transform=b.transAxes, va='top'); b.text(0.03, 0.78, 'capital', color=BLUE, fontsize=6.3, transform=b.transAxes, va='top')
fin(fig, 'pj1.png')
# ---- star98
s = pd.read_csv(os.path.join(D, 'star98.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.8), dpi=300)
a.plot(s.LOWINC, s.PCTABOVE, 'o', ms=1.8, color=BLUE, alpha=0.7); sty(a, 'low-income students (%)', 'above median (%)')
F = s.drop(columns=['PCTABOVE', 'NABOVE', 'NBELOW']); C = np.corrcoef(F.T.values)
im = b.imshow(np.abs(C), cmap='Blues', vmin=0, vmax=1); b.set_xticks([]); b.set_yticks([]); b.set_xlabel('the 20 features, |correlation|', fontsize=7)
cb = fig.colorbar(im, ax=b, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
fin(fig, 'pj2.png')
# ---- statecrime
cr = pd.read_csv(os.path.join(D, 'statecrime.csv'), index_col=0)
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.8), dpi=300)
for ax, xc, yc, yl in [(a, 'single', 'violent', 'violent crimes per 100,000'), (b, 'single', 'murder', 'murders per 100,000')]:
    ax.plot(cr[xc], cr[yc], 'o', ms=2.2, color=BLUE); dc = cr.loc['District of Columbia']
    ax.plot(dc[xc], dc[yc], 'o', ms=3, color=RED); ax.annotate('DC', (dc[xc], dc[yc]), xytext=(-12, -2), textcoords='offset points', fontsize=6, color=RED)
    sty(ax, 'families, no spouse present (%)', yl)
fin(fig, 'pj3.png')
print('ok')
