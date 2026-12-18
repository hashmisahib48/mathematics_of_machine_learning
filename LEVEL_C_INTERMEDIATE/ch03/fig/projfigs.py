"""Sidebar figures of Problems 3-1 to 3-3 (real data)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- Longley: eigenvalues of the correlation matrix
l = pd.read_csv(os.path.join(D, 'longley.csv')); X = l.drop(columns='TOTEMP')
ev = np.linalg.eigvalsh(X.corr().values)[::-1]
fig, ax = plt.subplots(figsize=(2.05, 1.45), dpi=300)
ax.bar(range(1, 7), ev, color=BLUE, width=0.6); ax.set_yscale('log'); ax.set_xticks(range(1, 7))
for j, e in enumerate(ev): ax.text(j + 1, e * 1.35, f'{e:.4f}' if e < 0.01 else f'{e:.3f}', ha='center', fontsize=5.2)
ax.set_ylim(1e-4, 20); sty(ax, 'component $j$', r'eigenvalue $\lambda_j$'); fin(fig, 'pj1.png')
# ---- Linnerud: scores of the 20 men and the loadings of the six variables
d = pd.read_csv(os.path.join(D, 'linnerud.csv')); Z = StandardScaler().fit_transform(d)
p = PCA(2).fit(Z); S = p.transform(Z)
fig, ax = plt.subplots(figsize=(2.05, 1.9), dpi=300)
ax.plot(S[:, 0], S[:, 1], 'o', ms=2.6, color=BLUE, mec='none')
for j, nm in enumerate(d.columns):
    u = 3.0 * p.components_[:, j]; arr(ax, (0, 0), tuple(u), c=RED, lw=0.6, ms=4)
lab = {'Chins': (2.75, 0.95, 'Chins,\nSitups'), 'Jumps': (0.95, 2.0, 'Jumps'), 'Weight': (-1.75, 1.6, 'Weight,\nWaist'), 'Pulse': (1.0, -1.75, 'Pulse')}
for nm, (a, b, t) in lab.items(): ax.text(a, b, t, fontsize=5.4, color=RED, ha='center', va='center', linespacing=0.9)
ax.axhline(0, color=GRID, lw=0.4); ax.axvline(0, color=GRID, lw=0.4)
sty(ax, '$z_1$', '$z_2$'); fin(fig, 'pj2.png')
# ---- breast cancer: cross-validated accuracy against k
B = load_breast_cancer(); cv = StratifiedKFold(5, shuffle=True, random_state=0); K = [1, 2, 3, 5, 7, 10, 20, 30]
r = pd.read_csv(os.path.join(D, 'cancer_pca_ratios.csv'))['ratio'].values[:6]
fig, ax = plt.subplots(figsize=(2.05, 1.45), dpi=300)
ax.bar(range(1, 7), r, color=BLUE, width=0.6); ax.set_xticks(range(1, 7))
for j, e in enumerate(r): ax.text(j + 1, e + 0.012, f'{e:.4f}', ha='center', fontsize=5.2)
ax.set_ylim(0, 0.5); sty(ax, 'component $j$', r'ratio $r_j$'); fin(fig, 'pj3.png')
print('ok')
