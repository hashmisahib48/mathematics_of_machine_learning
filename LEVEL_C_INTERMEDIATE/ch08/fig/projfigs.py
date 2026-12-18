"""Sidebar figures of Problems 8-1 to 8-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from sklearn import svm
from sklearn.linear_model import Perceptron
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.preprocessing import StandardScaler
D = lambda f: os.path.join(HERE, '..', 'data', f)
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
def lines(ax, w, b, t, c=NAVY):
    for k, ls in [(0, '-'), (1, '--'), (-1, '--')]: ax.plot(t, (k - b - w[0] * t) / w[1], ls, color=c, lw=1 if k == 0 else 0.6)
# ---- 8-1
bc = load_breast_cancer(); j = [list(bc.feature_names).index(c) for c in ['worst radius', 'worst concave points']]
Z = StandardScaler().fit_transform(bc.data[:, j]); y = np.where(bc.target == 1, 1, -1)
s = svm.SVC(kernel='linear', C=1).fit(Z, y); T = pd.read_csv(D('p8_1_tumors.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.8), dpi=300)
ax.plot(*Z[y < 0].T, 'o', ms=1.4, color=RED, alpha=0.4, mec='none', label='malignant')
ax.plot(*Z[y > 0].T, 'o', ms=1.4, color=BLUE, alpha=0.4, mec='none', label='benign')
lines(ax, s.coef_[0], s.intercept_[0], np.linspace(-1.2, 2.2, 20))
ax.plot(T.radius, T.concave, 's', ms=3.6, mfc='none', mec='black', mew=0.7, label='table')
ax.set_xlim(-2, 4); ax.set_ylim(-2, 3); sty(ax, 'worst radius (std.)', 'worst concave points (std.)'); ax.legend(fontsize=5.4, handlelength=1, loc='lower right')
fin(fig, 'pj1.png')
# ---- 8-2
ir = load_iris(); P = ir.data[:, 2:]; t = np.where(ir.target == 0, 1, -1)
T2 = pd.read_csv(D('p8_2_iris.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
for k, c, mk in [(0, OR, 'o'), (1, BLUE, 's'), (2, GREEN, '^')]:
    ax.plot(*P[ir.target == k].T, mk, ms=1.8, color=c, mec='none', alpha=0.8, label=ir.target_names[k])
ax.plot(T2.petal_length, T2.petal_width, 'o', ms=5, mfc='none', mec='black', mew=0.7, label='table')
for _, r in T2.iterrows(): ax.text(r.petal_length + 0.15, r.petal_width - 0.2, str(int(r.flower)), fontsize=5.6)
ax.set_ylim(-0.2, 2.8); ax.set_xlim(0.5, 7.2); sty(ax, 'petal length (cm)', 'petal width (cm)'); ax.legend(fontsize=5.2, handlelength=1, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.8)
fin(fig, 'pj2.png')
# ---- 8-3
wi = load_wine(); k = wi.target < 2; Xw = wi.data[k][:, [0, 12]]; yw = wi.target[k]; Tw = pd.read_csv(D('p8_3_wines.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
ax.plot(*Xw[yw == 0].T, 'o', ms=1.8, color=RED, mec='none', alpha=0.7, label='cultivar 0')
ax.plot(*Xw[yw == 1].T, 's', ms=1.8, color=BLUE, mec='none', alpha=0.7, label='cultivar 1')
ax.plot(Tw.alcohol, Tw.proline, 'o', ms=5, mfc='none', mec='black', mew=0.7, label='table')
for _, r in Tw.iterrows(): ax.text(r.alcohol + 0.08, r.proline + 30, str(int(r.wine)), fontsize=5.6)
sty(ax, 'alcohol', 'proline'); ax.legend(fontsize=5.2, handlelength=1, loc='upper left')
fin(fig, 'pj3.png')
print('ok')
