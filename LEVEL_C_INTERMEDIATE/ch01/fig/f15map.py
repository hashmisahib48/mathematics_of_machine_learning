"""Figure 1.5-1: the twelve chapters of Level C by part, the sections of Chapter 2 each one uses,
the dependencies between chapters, and the topics that continue in Level D."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
PARTS = [('I', 'FOUNDATIONS', '#1A3F7A', [(1, 'From Level B\nto Level C', ''), (2, 'Mathematical\nToolkit III', '')]),
         ('II', 'PROJECTIONS AND\nCLUSTERING', '#1A8A8A', [(3, 'PCA, incremental\nPCA, truncated SVD', '2.1'), (4, 'Agglomerative\nclustering', ''),
                                                         (5, 'Mini-batch and\nbisecting k-means', ''), (6, 'Gaussian mixtures\nand EM', '2.3'),
                                                         (7, 'DBSCAN, affinity\npropagation', '')]),
         ('III', 'MARGINS AND\nKERNELS', '#2E6DB4', [(8, 'Linear support\nvector machines', '2.2, 2.4'), (9, 'Kernel SVMs,\nSVC, NuSVC, SVR', '2.2, 2.4'),
                                                     (10, 'Kernel ridge,\nkernel density', '2.2')]),
         ('IV', 'ENSEMBLES', '#7B3FA0', [(11, 'Bagging, random\nforests, extra trees', '2.2, 2.5'), (12, 'AdaBoost and\nweak learners', '2.6')])]
Wd, Hd = 4.4, 2.2
fig = plt.figure(figsize=(Wd, Hd), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis('off')
cw, gap, x0, top, hh, bh, rh = 1.04, 0.07, 0.02, 0.03, 0.25, 0.27, 0.32
pos = {}
for c, (num, name, col, chs) in enumerate(PARTS):
    xx = x0 + c * (cw + gap)
    ax.add_patch(FancyBboxPatch((xx, top), cw, hh, boxstyle='round,pad=0,rounding_size=0.04', fc=col, ec='none'))
    ax.text(xx + 0.07, top + hh / 2, num, color='white', fontsize=7.5, weight='bold', va='center')
    ax.text(xx + 0.3, top + hh / 2, name, color='white', fontsize=4.9, va='center', family='Carlito', weight='bold', linespacing=1.0)
    bw = cw - 0.1 if c == 1 else cw
    for r, (n, t, sec) in enumerate(chs):
        yy = top + hh + 0.08 + r * rh; pos[n] = (xx, yy)
        ax.add_patch(FancyBboxPatch((xx, yy), bw, bh, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=col, lw=0.9))
        ax.add_patch(FancyBboxPatch((xx, yy), 0.19, bh, boxstyle='round,pad=0,rounding_size=0.04', fc=col, ec=col, lw=0.9))
        ax.text(xx + 0.095, yy + bh / 2, str(n), color='white', fontsize=6.6, weight='bold', ha='center', va='center')
        ax.text(xx + 0.22, yy + bh / 2, t, color=NAVY, fontsize=5.2, ha='left', va='center', linespacing=1.0)
        if sec: ax.text(xx + bw - 0.03, yy + 0.045, '§' + sec, color=OR, fontsize=4.6, ha='right', va='top', weight='bold')
# Chapter 2's sections under its box
xx, yy = pos[2]
S = ['§2.1 Singular value decomposition', '§2.2 Inner products, kernels', '§2.3 Jensen, KL divergence', '§2.4 Duality, KKT conditions',
     '§2.5 Bootstrap, averages', '§2.6 Additive models']
for k, s in enumerate(S): ax.text(xx + 0.02, yy + bh + 0.09 + k * 0.105, s, fontsize=4.7, color=OR, va='center', ha='left')
def below(a, b, c=GREY):
    (xa, ya), (xb, yb) = pos[a], pos[b]
    arr(ax, (xa + 0.55, ya + bh), (xb + 0.55, yb), c=c, lw=0.6, ms=4)
for a, b in [(4, 5), (8, 9), (9, 10), (11, 12)]: below(a, b)
xa, ya = pos[4]; xb, yb = pos[7]
lane = xa + cw - 0.05; ax.plot([xa + cw - 0.1, lane, lane], [ya + bh / 2, ya + bh / 2, yb + bh / 2], color=GREY, lw=0.6)
arr(ax, (lane, yb + bh / 2), (xb + cw - 0.1, yb + bh / 2), c=GREY, lw=0.6, ms=4)
# Level D continues where Level C ends
yy = top + hh + 0.08 + 5 * rh + 0.02
ax.add_patch(FancyBboxPatch((x0, yy), Wd - 2 * x0, 0.23, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=GREY, lw=0.8, ls=(0, (3, 2))))
ax.text(x0 + 0.08, yy + 0.115, 'NEXT: LEVEL D', color=GREY, fontsize=5.2, va='center', family='Carlito', weight='bold')
ax.text(x0 + 0.85, yy + 0.115, 'gradient boosting and histogram gradient boosting  ·  feature selection  ·  multiclass strategies',
        color=GREY, fontsize=5.6, va='center', style='italic')
fig.savefig(os.path.join(HERE, 'png', 'f15.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
