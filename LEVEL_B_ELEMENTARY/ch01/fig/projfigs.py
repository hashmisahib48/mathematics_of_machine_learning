"""Sidebar figures and data tables for the three case studies of Chapter 1 (real data)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import Rectangle
from sklearn.datasets import load_wine, load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
def two(h): return plt.subplots(2, 1, figsize=(1.75, h), dpi=300)
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7.5); ax.set_ylabel(yl, fontsize=7.5); ax.tick_params(labelsize=7, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.25, h_pad=0.7); fig.savefig(os.path.join(HERE, 'png', n), dpi=300, facecolor='white'); plt.close(fig)
cols, mk = [BLUE, OR, RED], ['o', 's', '^']
# ---- P1-1 wines: color intensity and proline, class means, wine 100
W = load_wine(); X, y = W.data, W.target; nm = list(W.feature_names)
C, Pr = X[:, nm.index('color_intensity')], X[:, nm.index('proline')]
fig, ax = plt.subplots(figsize=(1.75, 1.5), dpi=300)
for k in range(3):
    ax.plot(C[y == k], Pr[y == k], mk[k], ms=2.3, color=cols[k], alpha=0.55, mew=0, label=f'cultivar {k}')
    ax.plot(C[y == k].mean(), Pr[y == k].mean(), '*', ms=9, color=cols[k], mec=NAVY, mew=0.6)
ax.plot(C[100], Pr[100], 'D', ms=4.5, mfc='white', mec=NAVY, mew=1.0); ax.annotate('wine 100', (C[100], Pr[100]), (6.2, 190), fontsize=6.5, color=NAVY, arrowprops=dict(arrowstyle='-', color=NAVY, lw=0.5))
ax.legend(fontsize=6.0, frameon=False, loc='upper right', handletextpad=0.1, borderaxespad=0.1)
ax.set_ylim(120, 1750)
sty(ax, 'color intensity', 'proline'); fin(fig, 'pj1.png')
# ---- P1-2 diabetes: the serum measurements s1 and s2
D = load_diabetes()
fig, b = plt.subplots(figsize=(1.75, 1.2), dpi=300)
b.plot(D.data[:, 4], D.data[:, 5], 'o', ms=1.6, color=BLUE, alpha=0.5, mew=0); sty(b, 's1', 's2')
b.set_xticks([-0.1, 0, 0.1]); b.set_yticks([-0.1, 0, 0.1]); fin(fig, 'pj2.png')
# ---- P1-3 tumors: mean radius of the malignant tumors in the two halves of the data
B = load_breast_cancer(); r = B.data[:, list(B.feature_names).index('mean radius')]; t = B.target
fig, b = plt.subplots(figsize=(1.75, 1.3), dpi=300)
idx = np.arange(len(t)); m = t == 0
b.plot(idx[m & (idx < 285)], r[m & (idx < 285)], 'o', ms=1.8, color=RED, alpha=0.7, mew=0, label='batch 1')
b.plot(idx[m & (idx >= 285)], r[m & (idx >= 285)], 's', ms=1.8, color=OR, alpha=0.9, mew=0, label='batch 2')
b.axvline(284.5, color=GREY, lw=0.6, ls=(0, (3, 2))); b.set_ylim(8, 34); b.legend(fontsize=6.3, frameon=False, loc='upper center', ncol=2, handletextpad=0.1, borderaxespad=0.1, columnspacing=0.8)
sty(b, 'row of the data', 'mean radius'); fin(fig, 'pj3.png')
# ---- data tables for the hand calculations (pictures for the sidebar), values from verify/problems.txt
def tab(name, head, rows, cw, rh=0.19, hh=0.19, fs=7.2):
    Wd = 1.75; Hd = hh + rh * len(rows) + 0.02
    fig = plt.figure(figsize=(Wd, Hd), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis('off')
    xs = np.concatenate([[0], np.cumsum(cw)]) * Wd / sum(cw)
    for j, h in enumerate(head):
        ax.add_patch(Rectangle((xs[j], 0), xs[j + 1] - xs[j], hh, fc=NAVY, ec='white', lw=0.5))
        ax.text((xs[j] + xs[j + 1]) / 2, hh / 2, h, color='white', ha='center', va='center', fontsize=fs, weight='bold', family='Liberation Serif', linespacing=1.12)
    for i, rw in enumerate(rows):
        for j, v in enumerate(rw):
            ax.add_patch(Rectangle((xs[j], hh + i * rh), xs[j + 1] - xs[j], rh, fc=LB if i % 2 == 0 else 'white', ec='#B8C4D6', lw=0.4))
            ax.text((xs[j] + xs[j + 1]) / 2, hh + (i + 0.5) * rh, v, ha='center', va='center', fontsize=fs, family='Liberation Serif', color='#222222')
    fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
import csv
R = list(csv.reader(open(os.path.join(HERE, '..', 'data', 'p1_1_wine_centers.csv'))))[1:]
tab('pt1.png', ['', 'Wines', 'Color', 'Proline'], [['Cultivar 0', R[0][1], R[0][2], R[0][3]], ['Cultivar 1', R[1][1], R[1][2], R[1][3]],
    ['Cultivar 2', R[2][1], R[2][2], R[2][3]], ['Wine 100', '', R[3][2], R[3][3]], ['Std. dev.', '178', f'{float(R[4][2]):.2f}', f'{float(R[4][3]):.1f}']], [1.15, 0.7, 0.8, 1.0])
R = list(csv.reader(open(os.path.join(HERE, '..', 'data', 'p1_2_diabetes_weights.csv'))))[1:]
tab('pt2.png', ['Feature', 'Weight', 'Feature', 'Weight'], [[R[i][0], R[i][1].replace('-', '−'), R[i + 5][0], R[i + 5][1].replace('-', '−')] for i in range(5)], [1, 1, 1, 1])
R = list(csv.reader(open(os.path.join(HERE, '..', 'data', 'p1_3_tumor_batches.csv'))))[1:]
tab('pt3.png', ['Batch', 'Rows', '$n$', 'Mean', 'Var.'], [[x[0], x[1].replace('-', '–'), x[2], x[3], x[4]] for x in R], [0.75, 1.1, 0.6, 0.95, 0.9])
print('ok')
