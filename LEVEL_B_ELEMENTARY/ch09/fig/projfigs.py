"""Sidebar figures of Problems 9-1 to 9-3 (real data)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- spector
s = pd.read_csv(os.path.join(D, 'spector.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.8), dpi=300)
for g, c, mk, lab in [(0, BLUE, 'o', 'no improvement'), (1, RED, 's', 'improved')]:
    for psi, fc in [(0, 'none'), (1, c)]:
        d = s[(s.GRADE == g) & (s.PSI == psi)]
        ax.plot(d.GPA, d.TUCE, mk, ms=3.4, mec=c, mfc=fc, mew=0.8, label=lab if psi == 1 else None)
l = L().fit(s[['GPA', 'TUCE']].values, s.GRADE.values)
g = np.linspace(2.0, 4.1, 50); w = l.coef_[0]; b = l.intercept_[0]
ax.plot(g, -(b + w[0] * g) / w[1], color=NAVY, lw=0.9)
ax.set_xlim(2.0, 4.1); ax.set_ylim(10, 31); sty(ax, 'GPA', 'TUCE score')
ax.legend(fontsize=5.6, loc='upper center', ncol=2, handlelength=0.8, bbox_to_anchor=(0.5, 1.14))
fin(fig, 'pj1.png')
# ---- modechoice
mc = pd.read_csv(os.path.join(D, 'modechoice.csv'))
F = ['hinc', 'psize', 'gc_air', 'gc_train', 'gc_bus', 'gc_car']
Z = L().fit(mc[F].values, mc['mode'].values).transform(mc[F].values)
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
for k, (c, nm, mk) in enumerate(zip([BLUE, GREEN, OR, RED], ['air', 'train', 'bus', 'car'], 'os^D')):
    d = Z[mc['mode'].values == k + 1]; ax.plot(d[:, 0], d[:, 1], mk, ms=2.0, color=c, alpha=0.8, mec='none', label=nm)
sty(ax, '$z_1$', '$z_2$'); ax.legend(fontsize=5.6, ncol=4, handlelength=0.7, columnspacing=0.5, loc='upper center', bbox_to_anchor=(0.5, 1.13))
fin(fig, 'pj2.png')
# ---- digits
X, y = load_digits(return_X_y=True)
cnt = np.array([[(X[y == k].var(0) == 0)[j] for k in range(10)] for j in range(64)]).sum(1).reshape(8, 8)
r = L().fit(X, y).explained_variance_ratio_
fig, (p, q) = plt.subplots(2, 1, figsize=(2.05, 3.0), dpi=300, gridspec_kw=dict(height_ratios=[1, 1.25]))
p.bar(range(1, 10), r, color=BLUE, width=0.65); p.set_xticks(range(1, 10)); sty(p, 'discriminant direction $j$', 'explained ratio')
im = q.imshow(cnt, cmap='Blues', vmin=0, vmax=10); q.set_xticks([]); q.set_yticks([])
for i in range(8):
    for j in range(8):
        q.text(j, i, str(cnt[i, j]), ha='center', va='center', fontsize=5.2, color='white' if cnt[i, j] > 6 else NAVY)
q.set_title('classes in which a pixel is constant', fontsize=6.6, pad=2)
fin(fig, 'pj3.png')
print('ok')
