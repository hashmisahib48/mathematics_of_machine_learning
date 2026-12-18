"""Sidebar figures for the three problems of Chapter 2 (real data, 1.75 in, captioned)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib')); sys.path.insert(0, HERE)
from figstyle import *
from sklearn.datasets import load_digits, load_iris, load_diabetes
import importlib.util
spec = importlib.util.spec_from_file_location('sc', os.path.join(HERE, 'sidecap.py'))
P = lambda n: os.path.join(HERE, 'png', n)
def fin(fig, n): fig.tight_layout(pad=0.3); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# P2-1 the first digit and its singular values
D = load_digits(); X = D.images[0]; d = np.linalg.svd(X, compute_uv=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(2.05, 1.15), dpi=300, gridspec_kw={'width_ratios': [1, 1.25]})
a1.imshow(X, cmap='gray_r', vmin=0, vmax=16); a1.set_xticks([]); a1.set_yticks([])
a2.bar(np.arange(1, 9), d, color=BLUE, width=0.7); a2.set_xticks(range(1, 9)); sty(a2, '$j$', '$d_j$')
fin(fig, 'pp1.png')
# P2-2 iris petals with the four flowers of the table
I = load_iris(); Pt = I.data[:, 2:]; ids = [24, 98, 50, 100]
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
for k, (c, m) in enumerate([(BLUE, 'o'), (OR, 's'), (GREEN, '^')]):
    s = I.target == k; ax.scatter(Pt[s, 0], Pt[s, 1], s=6, color=c, marker=m, alpha=0.55, label=I.target_names[k])
for i in ids:
    ax.scatter(*Pt[i], s=30, facecolor='none', edgecolor=RED, lw=1.0, zorder=4); ax.text(Pt[i, 0] + 0.15, Pt[i, 1] - 0.22, str(i), fontsize=6.3, color=RED)
ax.legend(fontsize=5.8, loc='upper left', handletextpad=0.1, markerscale=1.5); sty(ax, 'petal length (cm)', 'petal width (cm)'); fin(fig, 'pp2.png')
# P2-3 progression against bmi with the first stump
Db = load_diabetes(scaled=False); y = Db.target; bmi = Db.data[:, 2]
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
ax.scatter(bmi, y, s=3, color=GREY, alpha=0.6)
ax.axvline(27.25, color=OR, lw=1.0, ls=':', label='threshold 27.25')
ax.axhline(152.13, color=BLUE, lw=0.9, ls='--', label='$F_0$'); ax.legend(fontsize=6, loc='upper left')
sty(ax, 'bmi (kg/m$^2$)', 'progression $y$'); fin(fig, 'pp3.png')
src = open(os.path.join(HERE, 'sidecap.py')).read().split('\ncap(')[0]; exec(src)
cap('pp1.png', 'Figure P2-1', r'The first image of the digits data, a zero, and its eight singular values.', 'pp1s.png')
cap('pp2.png', 'Figure P2-2', r'Petal length and width of the 150 iris flowers; the four of the table are circled.', 'pp2s.png')
cap('pp3.png', 'Figure P2-3', r'Progression against body mass index for the 442 patients, with the mean $F_0$ and the threshold of the first stump.', 'pp3s.png')
print('ok')
