"""Figure 1.5-1: the ten chapters by part, the order in which they depend on one another, and where Level C begins."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import FancyBboxPatch
PARTS = [('I', 'FOUNDATIONS', '#1A3F7A', [(1, 'From Level A\nto Level B'), (2, 'Mathematical\nToolkit II')]),
         ('II', 'SPARSE LINEAR\nMODELS', '#1A8A8A', [(3, 'Lasso'), (4, 'Elastic net and\npaths')]),
         ('III', 'LINEAR\nCLASSIFIERS', '#2E6DB4', [(5, 'Perceptron'), (6, 'SGD classifiers,\npassive-aggressive'), (7, 'Softmax\nregression')]),
         ('IV', 'PROBABILISTIC\nAND DISTANCE', '#7B3FA0', [(8, 'Naive Bayes II'), (9, 'LDA and QDA'), (10, 'Nearest centroid,\nradius neighbors')])]
Wd, Hd = 4.4, 1.82
fig = plt.figure(figsize=(Wd, Hd), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis('off')
x0, bw, gap, bh, rh, top = 1.0, 0.95, 0.15, 0.27, 0.34, 0.05
pos = {}
for r, (num, name, c, chs) in enumerate(PARTS):
    yy = top + r * rh
    ax.add_patch(FancyBboxPatch((0.02, yy), 0.8, bh, boxstyle='round,pad=0,rounding_size=0.04', fc=c, ec='none'))
    ax.text(0.09, yy + bh / 2, num, color='white', fontsize=8, weight='bold', va='center')
    ax.text(0.27, yy + bh / 2, name, color='white', fontsize=4.9, va='center', family='Carlito', weight='bold', linespacing=1.0)
    for k, (n, t) in enumerate(chs):
        xx = x0 + k * (bw + gap); pos[n] = (xx, yy)
        ax.add_patch(FancyBboxPatch((xx, yy), bw, bh, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=c, lw=0.9))
        ax.add_patch(FancyBboxPatch((xx, yy), 0.2, bh, boxstyle='round,pad=0,rounding_size=0.04', fc=c, ec=c, lw=0.9))
        ax.text(xx + 0.1, yy + bh / 2, str(n), color='white', fontsize=7, weight='bold', ha='center', va='center')
        ax.text(xx + 0.6, yy + bh / 2, t, color=NAVY, fontsize=6.2 if max(map(len, t.split('\n'))) < 17 else 5.6, ha='center', va='center', linespacing=1.0)
def right(n): x, y = pos[n]; return (x + bw, y + bh / 2)
def left(n): x, y = pos[n]; return (x, y + bh / 2)
for a, b in [(1, 2), (3, 4), (5, 6), (6, 7), (9, 10)]: arr(ax, right(a), left(b), c=GREY, lw=0.7, ms=5)
# Chapter 2 feeds every later part: a spine on the right
xs = x0 + 3 * bw + 2 * gap + 0.12; x2, y2 = right(2); nP = len(PARTS)
ax.plot([x2, xs], [y2, y2], color=OR, lw=0.9); ax.plot([xs, xs], [y2, top + (nP - 1) * rh + bh / 2], color=OR, lw=0.9)
for r in range(1, nP):
    yy = top + r * rh + bh / 2; last = PARTS[r][3][-1][0]; xr = right(last)[0]
    arr(ax, (xs, yy), (xr + 0.02, yy), c=OR, lw=0.9, ms=5)
ax.text(x2 + 0.08, y2 - 0.04, 'Chapter 2 is used by every later part', fontsize=5.6, color=OR, ha='left', va='bottom', style='italic')
# Level C begins where Level B ends: a dashed row in grey
yy = top + nP * rh + 0.02
ax.add_patch(FancyBboxPatch((0.02, yy), 0.8, bh, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=GREY, lw=0.8, ls=(0, (3, 2))))
ax.text(0.42, yy + bh / 2, 'NEXT: LEVEL C', color=GREY, fontsize=4.9, va='center', ha='center', family='Carlito', weight='bold')
for k, t in enumerate(['Principal\ncomponents', 'Hierarchical\nclustering', 'Feature\nselection']):
    xx = x0 + k * (bw + gap)
    ax.add_patch(FancyBboxPatch((xx, yy), bw, bh, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=GREY, lw=0.8, ls=(0, (3, 2))))
    ax.text(xx + bw / 2, yy + bh / 2, t, color=GREY, fontsize=6.2, ha='center', va='center', linespacing=1.0, style='italic')
fig.savefig(os.path.join(HERE, 'png', 'f15.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
