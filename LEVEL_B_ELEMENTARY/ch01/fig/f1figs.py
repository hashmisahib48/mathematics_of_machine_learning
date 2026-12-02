"""Figures of Chapter 1 (sidebar width 1.75 in, chapter map at main-column width)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Lasso
P = lambda n: os.path.join(HERE, 'png', n)
def fin(fig, n): fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7.5); ax.set_ylabel(yl, fontsize=7.5); ax.tick_params(labelsize=7, length=2.2)
W = load_wine(); X, y = W.data, W.target; nm = list(W.feature_names)
cols, mk = [BLUE, OR, RED], ['o', 's', '^']
# 1.1-1 the running example
fig, (a, b) = plt.subplots(2, 1, figsize=(1.75, 2.75), dpi=300)
f, p = X[:, nm.index('flavanoids')], X[:, nm.index('proline')]
for k in range(3): a.plot(f[y == k], p[y == k], mk[k], ms=2.4, color=cols[k], alpha=0.85, mew=0, label=f'cultivar {k}')
a.legend(fontsize=6.3, frameon=False, loc='upper left', handletextpad=0.1, borderaxespad=0.1)
sty(a, 'flavanoids', 'proline'); a.set_ylim(200, 2150)
b.hist([X[y == k, 0] for k in range(3)], bins=np.arange(11, 15.01, 0.25), stacked=True, color=cols, alpha=0.85)
sty(b, 'alcohol', 'wines')
fig.tight_layout(pad=0.3, h_pad=0.6); fin(fig, 'f11.png')
# 1.3-1 the three roles of an estimator
fig = plt.figure(figsize=(1.75, 2.2), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(12.6, 0); ax.axis('off')
def bx(x, yy, w, h, t, fc, ec, fs=6.4): ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle='round,pad=0,rounding_size=0.3', fc=fc, ec=ec, lw=0.8)); ax.text(x + w / 2, yy + h / 2, t, ha='center', va='center', fontsize=fs, color=NAVY)
bx(2.2, 0.2, 5.6, 1.5, 'estimator\n$\\mathtt{fit}$, $\\mathtt{get\\_params}$', LGREY, GREY)
bx(0.1, 3.4, 4.6, 2.3, 'transformer\n$\\mathtt{transform}$\nnew table', '#E7F4EC', GREEN)
bx(5.3, 3.4, 4.6, 2.3, 'predictor\n$\\mathtt{predict}$, $\\mathtt{score}$\n$\\mathtt{predict\\_proba}$', LB, BLUE)
bx(1.4, 7.3, 7.2, 2.5, 'incremental learner\n$\\mathtt{partial\\_fit}$, one batch\nat a time', PINK, RED)
ax.text(5.0, 11.3, 'StandardScaler, LDA: transformers\nGaussianNB, SGDClassifier:\npredictors with partial_fit', ha='center', va='center', fontsize=5.9, color=GREY, style='italic')
for p_, q_ in [((4.0, 1.7), (2.4, 3.4)), ((6.0, 1.7), (7.6, 3.4)), ((2.4, 5.7), (3.6, 7.4)), ((7.6, 5.7), (6.4, 7.4))]: arr(ax, p_, q_, c=GREY, lw=0.7, ms=5)
fin(fig, 'f13.png')
# 1.4-1 two previews: discriminant coordinates and lasso weights
S = StandardScaler().fit_transform(X); T = LinearDiscriminantAnalysis().fit(S, y).transform(S)
las = Lasso(alpha=0.05).fit(S[:, 1:], S[:, 0])
fig, (a, b) = plt.subplots(2, 1, figsize=(1.75, 2.9), dpi=300)
for k in range(3): a.plot(T[y == k, 0], T[y == k, 1], mk[k], ms=2.4, color=cols[k], alpha=0.85, mew=0)
sty(a, 'discriminant 1', 'discriminant 2')
lab = ['malic acid', 'ash', 'alcalinity', 'magnesium', 'phenols', 'flavanoids', 'nonflav.', 'proanth.', 'color', 'hue', 'OD280', 'proline']
yy = np.arange(12)[::-1]; c = [BLUE if v != 0 else GRID for v in las.coef_]
b.barh(yy, las.coef_, color=c, height=0.7); b.axvline(0, color=GREY, lw=0.6)
b.set_yticks(yy); b.set_yticklabels(lab, fontsize=5.6); sty(b, 'lasso weight', '')
for k, v in enumerate(las.coef_):
    if v == 0: b.text(0.012, yy[k], '0', va='center', fontsize=5.6, color=GREY)
fig.tight_layout(pad=0.3, h_pad=0.6); fin(fig, 'f14.png')
print('ok')
