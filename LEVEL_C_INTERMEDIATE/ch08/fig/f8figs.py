"""Figures 8.1-1, 8.2-1, 8.4-1, 8.7-1 and 8.7-2 (sidebar)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from sklearn import svm
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
X6 = np.array([[0, 0], [1, 0], [1, 1], [3, 1], [1, 3], [3, 3]], float); y6 = np.array([-1, -1, -1, 1, 1, 1])
X8 = np.vstack([X6, [[0, 1.5], [0.5, 0.5]]]); y8 = np.r_[y6, -1, 1]
def street(ax, w, b, lo, hi, c=NAVY, lw=1.1, fill=True):
    t = np.linspace(lo, hi, 50)
    for k, ls in [(0, '-'), (1, '--'), (-1, '--')]:
        ax.plot(t, (k - b - w[0] * t) / w[1], ls, color=c, lw=lw if k == 0 else 0.7)
    if fill: ax.fill_between(t, (-1 - b - w[0] * t) / w[1], (1 - b - w[0] * t) / w[1], color='#FDEBD0', zorder=0)
def pts(ax, X, y, lab=True):
    for i, (p, c) in enumerate(zip(X, y)):
        ax.plot(*p, 'o' if c > 0 else 's', ms=4.2, color=OR if c > 0 else BLUE, mec='white', mew=0.4, zorder=4)
        if lab: ax.text(p[0] + 0.13, p[1] + 0.13, str(i + 1), fontsize=6, color=NAVY, zorder=5)
# ---- 8.1-1
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
street(ax, [1, 1], -3, -0.6, 4)
t = np.linspace(-0.6, 4, 10); ax.plot(t, (4 - t) / 2, ':', color=GREY, lw=0.9)
pts(ax, X6, y6)
for i in [2, 3, 4]: ax.plot(*X6[i], 'o', ms=8, mfc='none', mec=RED, mew=0.8, zorder=5)
ax.annotate('', (1.5, 1.5), (2, 2), arrowprops=dict(arrowstyle='<->', lw=0.7, color=RED))
ax.text(2.05, 1.55, r'$\gamma=1/\Vert\mathbf{w}\Vert$', fontsize=6.3, color=RED)
ax.text(2.2, 0.3, '$x_1+2x_2=4$', fontsize=5.8, color=GREY)
ax.set_xlim(-0.6, 4); ax.set_ylim(-0.6, 3.8); ax.set_aspect('equal'); sty(ax, '$x_1$', '$x_2$')
fig.tight_layout(pad=0.2); fig.savefig(P('f811.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.2-1 losses
m = np.linspace(-1.5, 2.5, 400)
fig, ax = plt.subplots(figsize=(2.05, 1.5), dpi=300)
ax.plot(m, (m < 0) * 1.0, color=GREY, lw=1.0, label='0–1 loss')
ax.plot(m, np.maximum(0, 1 - m), color=NAVY, lw=1.3, label='hinge')
ax.plot(m, np.maximum(0, 1 - m) ** 2, color=OR, lw=1.1, ls='--', label='squared hinge')
ax.set_ylim(-0.1, 3.2); ax.axvline(1, color=GRID, lw=0.6); sty(ax, r'margin $m=yf(\mathbf{x})$', 'loss'); ax.legend(fontsize=5.6, handlelength=1.6)
fig.tight_layout(pad=0.2); fig.savefig(P('f821.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.4-1 soft margin, eight points
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
street(ax, [0.75, 0.75], -2, -0.6, 4); pts(ax, X8, y8)
for i, xi in [(2, 0.5), (6, 0.125), (7, 2.25)]:
    p = X8[i]; d = xi / 0.75 / 2 * y8[i]   # move along w/|w|^2 direction (1,1)*xi/(2*0.75)
    ax.annotate('', p + np.array([d, d]), p, arrowprops=dict(arrowstyle='-', lw=0.7, color=RED))
for i in [3, 4]: ax.plot(*X8[i], 'o', ms=8, mfc='none', mec=RED, mew=0.8, zorder=5)
ax.set_xlim(-0.6, 4); ax.set_ylim(-0.6, 3.8); ax.set_aspect('equal'); sty(ax, '$x_1$', '$x_2$')
fig.tight_layout(pad=0.2); fig.savefig(P('f841.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.7-1 breast cancer, C path
bc = load_breast_cancer(); Z = StandardScaler().fit_transform(bc.data); cv = StratifiedKFold(10, shuffle=True, random_state=0)
Cs = [0.001, 0.01, 0.1, 1, 10, 100]; nsv, acc = [], []
for C in Cs:
    nsv.append(len(svm.SVC(kernel='linear', C=C).fit(Z, bc.target).support_))
    acc.append(cross_val_score(make_pipeline(StandardScaler(), svm.SVC(kernel='linear', C=C)), bc.data, bc.target, cv=cv).mean())
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.plot(Cs, nsv, 'o-', ms=2.6, lw=1, color=BLUE); ax.set_xscale('log'); sty(ax, '$C$', 'support vectors', 7)
ax.yaxis.label.set_color(BLUE); a2 = ax.twinx(); a2.plot(Cs, np.array(acc) * 100, 's--', ms=2.6, lw=1, color=OR)
a2.set_ylabel('CV accuracy (%)', fontsize=7, color=OR); a2.tick_params(labelsize=6.3, length=2.2); a2.spines['right'].set_visible(True)
fig.tight_layout(pad=0.2); fig.savefig(P('f871.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.7-2 iris versicolor / virginica, two values of C
ir = load_iris(); k = ir.target > 0; Xi = ir.data[k, 2:]; yi = np.where(ir.target[k] == 2, 1, -1)
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.9), dpi=300, sharex=True)
rng = np.random.default_rng(0); J = Xi + rng.normal(0, 0.02, Xi.shape)
for ax, C in zip(axs, [0.01, 100]):
    s = svm.SVC(kernel='linear', C=C).fit(Xi, yi); w, b = s.coef_[0], s.intercept_[0]
    t = np.linspace(2.8, 7.2, 50)
    for kk, ls in [(0, '-'), (1, '--'), (-1, '--')]: ax.plot(t, (kk - b - w[0] * t) / w[1], ls, color=NAVY, lw=1 if kk == 0 else 0.6)
    ax.plot(*J[yi < 0].T, 's', ms=1.8, color=BLUE, mec='none', alpha=0.8, label='versicolor')
    ax.plot(*J[yi > 0].T, 'o', ms=1.8, color=OR, mec='none', alpha=0.8, label='virginica')
    sv = s.support_; ax.plot(*J[sv].T, 'o', ms=3.6, mfc='none', mec=RED, mew=0.5)
    ax.set_title(f'$C={C:g}$: {len(sv)} support vectors', fontsize=6.6, pad=2); ax.set_ylim(0.9, 2.6); ax.set_xlim(2.8, 7.2)
    sty(ax, 'petal length (cm)' if C == 100 else '', 'petal width (cm)')
axs[0].legend(fontsize=5.4, loc='upper left', handlelength=0.8)
fig.tight_layout(pad=0.2); fig.savefig(P('f872.png'), dpi=300, facecolor='white'); plt.close(fig)
print('nsv', nsv, 'acc', np.round(acc, 4))
for C in [0.01, 100]: print(C, len(svm.SVC(kernel='linear', C=C).fit(Xi, yi).support_))
