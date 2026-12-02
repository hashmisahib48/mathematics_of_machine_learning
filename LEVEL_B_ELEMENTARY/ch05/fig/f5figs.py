"""Figures of Chapter 5 (sidebar width 1.75 in); every number comes from the listings' data."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib')); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from figstyle import *
from perceptron import Perceptron
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
warnings.simplefilter('ignore')
P = lambda n: os.path.join(HERE, 'png', n)
def fin(fig, n): fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7.5, labelpad=1); ax.set_ylabel(yl, fontsize=7.5, labelpad=1); ax.tick_params(labelsize=7, length=2.2)
X = np.array([[3, 5], [0, 1], [2, 4], [5, 4], [1, 1], [0, 0]], float); y = np.array([1, -1, 1, 1, -1, -1])
def pts(ax, lab=True):
    for k, (a, b) in enumerate(X):
        if y[k] > 0: ax.plot(a, b, 's', ms=5, color=OR, mec=NAVY, mew=0.5, zorder=4)
        else: ax.plot(a, b, 'o', ms=5, mfc='white', mec=NAVY, mew=0.9, zorder=4)
        if lab: ax.text(a + 0.22, b + 0.12, str(k + 1), fontsize=6.5, color=NAVY)
def line(ax, w, b, **k):
    xs = np.linspace(-0.6, 6, 50)
    if abs(w[1]) > 1e-12: ax.plot(xs, -(w[0] * xs + b) / w[1], **k)
    else: ax.axvline(-b / w[0], **k)
# 5.1-1 the six students and the learned boundary
fig, ax = plt.subplots(figsize=(1.75, 1.6), dpi=300)
xx, yy = np.meshgrid(np.linspace(-0.6, 6, 200), np.linspace(-0.6, 6, 200))
ax.contourf(xx, yy, xx + yy - 3, levels=[-99, 0, 99], colors=['#EEF2F8', '#FDF0E0'])
line(ax, [1, 1], -3, color=NAVY, lw=1.1); pts(ax)
ax.text(3.3, 0.3, 'pass', fontsize=7, color=OR, style='italic'); ax.text(-0.4, 2.6, 'fail', fontsize=7, color=NAVY, style='italic')
ax.text(1.7, 1.55, '$x_1+x_2=3$', fontsize=6.8, color=NAVY, rotation=-38)
ax.set_xlim(-0.6, 6); ax.set_ylim(-0.6, 6); ax.set_aspect('equal'); sty(ax, 'written test $x_1$', 'practical test $x_2$')
fig.tight_layout(pad=0.25); fin(fig, 'f51.png')
# 5.2-1 geometry of one update: point 5 misclassified by w=(3,4), b=0; new w=(2,3), b=-1
fig, ax = plt.subplots(figsize=(1.75, 1.75), dpi=300)
pts(ax)
line(ax, [3, 4], 0, color=GREY, lw=0.9, ls=(0, (4, 2)))
line(ax, [2, 3], -1, color=BLUE, lw=1.1)
arr(ax, (0.9, -0.675), (0.9 + 0.3 * 3, -0.675 + 0.3 * 4), c=GREY, lw=0.8, ms=5)
arr(ax, (3.2, (1 - 2 * 3.2) / 3), (3.2 + 0.3 * 2, (1 - 2 * 3.2) / 3 + 0.3 * 3), c=BLUE, lw=0.9, ms=5)
ax.text(1.75, 0.65, '$\\mathbf{w}$', fontsize=7, color=GREY); ax.text(3.95, -1.25, '$\\mathbf{w}^{\\mathrm{new}}$', fontsize=7, color=BLUE)
ax.add_patch(Circle((1, 1), 0.42, fc='none', ec=RED, lw=0.9, zorder=5))
ax.text(1.4, 1.75, 'mistake', fontsize=6.5, color=RED)
ax.set_xlim(-0.6, 6); ax.set_ylim(-2.2, 6); sty(ax, '$x_1$', '$x_2$')
fig.tight_layout(pad=0.25); fin(fig, 'f52.png')
# 5.2-2 losses as functions of y t (Chapter 2)
fig, ax = plt.subplots(figsize=(1.75, 1.35), dpi=300)
m = np.linspace(-2, 2.5, 400)
ax.plot(m, (m <= 0).astype(float), color=GREY, lw=1.0, label='0–1')
ax.plot(m, np.maximum(0, -m), color=RED, lw=1.4, label='perceptron')
ax.plot(m, np.maximum(0, 1 - m), color=BLUE, lw=1.0, ls=(0, (4, 2)), label='hinge')
ax.legend(fontsize=6.3, loc='upper right', handlelength=1.6, borderaxespad=0.1)
ax.set_ylim(-0.1, 3.1); sty(ax, 'margin $y\\,t$', 'loss')
fig.tight_layout(pad=0.25); fin(fig, 'f53.png')
# 5.2-3 mistakes per epoch: separable and non-separable iris pairs (petal features)
I = load_iris(); Pt = I.data[:, 2:]; t = I.target
a = Perceptron(max_iter=40).fit(Pt, np.where(t == 0, 1, -1)).mistakes_
mm = t > 0; b = Perceptron(max_iter=40).fit(Pt[mm], np.where(t[mm] == 1, 1, -1)).mistakes_
fig, ax = plt.subplots(figsize=(1.75, 1.35), dpi=300)
ax.plot(range(1, len(b) + 1), b, 'o-', ms=2, lw=0.8, color=RED, label='versicolor/virginica')
ax.plot(range(1, len(a) + 1), a, 's-', ms=2.5, lw=0.9, color=BLUE, label='setosa/others')
ax.legend(fontsize=6.0, loc='upper right', borderaxespad=0.1, handlelength=1.4); ax.set_ylim(0, max(b) * 1.45)
sty(ax, 'epoch', 'mistakes')
fig.tight_layout(pad=0.25); fin(fig, 'f54.png')
print('iris mistakes', a, b[:10], min(b), max(b))
# 5.7-1 breast cancer: mistakes per epoch of the class until convergence (training split of Listing 5.6)
B = load_breast_cancer(); Xtr, Xte, ytr, yte = train_test_split(B.data, B.target, test_size=0.25, random_state=0, stratify=B.target)
S = StandardScaler().fit(Xtr).transform(Xtr); o = Perceptron(max_iter=5000).fit(S, ytr); mk = np.array(o.mistakes_)
fig, ax = plt.subplots(figsize=(1.75, 1.35), dpi=300)
ax.plot(np.arange(1, len(mk) + 1), mk, color=BLUE, lw=0.7)
sty(ax, 'epoch', 'mistakes'); ax.set_xlim(0, len(mk) + 2)
fig.tight_layout(pad=0.25); fin(fig, 'f55.png')
print('cancer epochs', len(mk), 'first', mk[:5], 'max', mk.max(), 'mean last 50', mk[-50:].mean())
