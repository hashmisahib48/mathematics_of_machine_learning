"""Figures 6.1-1, 6.2-1, 6.2-2, 6.2-3 (sidebar) and 6.7-1 (main column)."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
warnings.simplefilter('ignore')
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
X = np.array([[1, 2], [2, 0], [-1, 1], [0, -2.]]); y = np.array([1, 1, -1, -1])
# ---- 6.1-1 data and two boundaries (exact minimizers, alpha = 0.1, from verify/examples.txt)
fig, ax = plt.subplots(figsize=(2.05, 2.55), dpi=300)
u = np.linspace(-2, 3, 50)
w, b = np.array([0.8, 0.4]), -0.6
for c, ls, lw in [(0, '-', 1.2), (1, '--', 0.7), (-1, '--', 0.7)]:
    ax.plot(u, (c - b - w[0] * u) / w[1], color=BLUE, ls=ls, lw=lw, label='hinge, $f=0$' if c == 0 else ('hinge, $f=\\pm1$' if c == 1 else None))
wl, bl = np.array([1.3978, 0.6951]), -0.8944
ax.plot(u, (-bl - wl[0] * u) / wl[1], color=GREEN, ls=':', lw=1.3, label='log loss, $f=0$')
ax.plot(X[y > 0, 0], X[y > 0, 1], 'o', color=BLUE, ms=5, label='$y=+1$')
ax.plot(X[y < 0, 0], X[y < 0, 1], 's', color=RED, ms=5, label='$y=-1$')
ax.plot([1], [0], '*', color=OR, ms=8, label='new point')
for i, (a, c) in enumerate(X): ax.annotate(str(i + 1), (a, c), xytext=(4, 3), textcoords='offset points', fontsize=6.5)
ax.set_xlim(-2, 3); ax.set_ylim(-3, 3); ax.set_aspect('equal'); sty(ax, '$x_1$', '$x_2$')
fig.legend(*ax.get_legend_handles_labels(), fontsize=5.4, loc='lower center', handlelength=1.5, ncol=2, columnspacing=0.6, borderaxespad=0.1)
fig.tight_layout(pad=0.2, rect=(0, 0.17, 1, 1)); fig.savefig(P('f61.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.2-1 five losses
fig, ax = plt.subplots(figsize=(2.05, 1.9), dpi=300)
m = np.linspace(-2.5, 2.5, 501)
ax.plot(m, (m <= 0) * 1.0, color='#9AA5B4', lw=1.0, label='zero-one')
ax.plot(m, np.maximum(0, -m), color=PUR, lw=1.1, label='perceptron')
ax.plot(m, np.maximum(0, 1 - m), color=BLUE, lw=1.4, label='hinge')
ax.plot(m, np.maximum(0, 1 - m) ** 2, color=RED, lw=1.1, label='squared hinge')
ax.plot(m, np.where(m >= -1, np.maximum(0, 1 - m) ** 2, -4 * m), color=OR, lw=1.4, ls='--', label='modified Huber')
ax.plot(m, np.logaddexp(0, -m), color=GREEN, lw=1.2, label='log loss')
ax.set_ylim(0, 5); ax.set_xlim(-2.5, 2.5); ax.axvline(0, color=GREY, lw=0.4)
sty(ax, 'margin $m=y\\,f(\\mathbf{x})$', '$L(m)$'); ax.legend(fontsize=5.4, loc='upper right', handlelength=1.6)
fig.tight_layout(pad=0.2); fig.savefig(P('f62.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.2-2 learning-rate schedules
fig, ax = plt.subplots(figsize=(2.05, 1.8), dpi=300)
t = np.logspace(0, 6, 300)
for al, c in [(1e-4, BLUE), (1e-2, TEAL)]:
    ax.loglog(t, 1 / (al * (al ** -0.75 + t - 1)), color=c, lw=1.3, label='optimal, $\\alpha=10^{%d}$' % round(np.log10(al)))
ax.loglog(t, 0.01 / t ** 0.5, color=OR, lw=1.2, label='invscaling, $\\eta_0=0.01$')
ax.loglog(t, 0.01 + 0 * t, color=RED, lw=1.0, ls='--', label='constant, $\\eta_0=0.01$')
sty(ax, 'update $t$', 'rate $\\eta_t$'); ax.legend(fontsize=5.3, loc='lower left', handlelength=1.6)
ax.set_ylim(3e-6, 40)
fig.tight_layout(pad=0.2); fig.savefig(P('f63.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.2-3 passive-aggressive step: geometry and step sizes
fig, (a1, a2) = plt.subplots(2, 1, figsize=(2.05, 3.4), dpi=300, gridspec_kw=dict(height_ratios=[1.25, 1]))
wt = np.array([0.5, 0.4]); x = np.array([-1, 1.]); yy = -1; l = max(0, 1 - yy * x @ wt); q = x @ x; C = 0.3
pts = {'PA': wt + l / q * yy * x, 'PA-I': wt + min(C, l / q) * yy * x, 'PA-II': wt + l / (q + 1 / (2 * C)) * yy * x}
g = np.linspace(-0.2, 1.6, 10)
a1.fill_between(g, g - 1, -1.0, color=LB, lw=0)           # w1 - w2 >= 1  <=>  w2 <= w1 - 1
a1.plot(g, g - 1, color=BLUE, lw=1.0); a1.text(1.25, -0.6, '$\\ell=0$', fontsize=6.5, color=BLUE)
a1.plot(*wt, 'o', color=NAVY, ms=4); a1.annotate('$\\mathbf{w}_t$', wt, xytext=(-12, 4), textcoords='offset points', fontsize=7)
for (nm, p), c in zip(pts.items(), [RED, OR, GREEN]):
    arr(a1, tuple(wt), tuple(p), c=c, lw=1.0, ms=6); a1.plot(*p, 'o', color=c, ms=3)
    off = {'PA': (5, -3), 'PA-I': (-4, -11), 'PA-II': (-22, 5)}[nm]
    a1.annotate(nm, p, xytext=off, textcoords='offset points', fontsize=6, color=c)
a1.set_xlim(-0.2, 1.6); a1.set_ylim(-0.6, 0.9); a1.set_aspect('equal'); sty(a1, '$w_1$', '$w_2$')
lv = np.linspace(0, 3, 200)
a2.plot(lv, lv, color=RED, lw=1.2, label='PA'); a2.plot(lv, np.minimum(0.5, lv), color=OR, lw=1.4, label='PA-I')
a2.plot(lv, lv / (1 + 1 / (2 * 0.5)), color=GREEN, lw=1.2, label='PA-II')
sty(a2, 'loss $\\ell_t$', 'step $\\tau_t$'); a2.legend(fontsize=5.6, loc='upper left', handlelength=1.5); a2.set_ylim(0, 2)
fig.tight_layout(pad=0.2, h_pad=0.5); fig.savefig(P('f64.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.7-1 online learning curve (same stream as Listing 6.4)
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
Xb, yb = load_breast_cancer(return_X_y=True)
Xa, Xt, ya, yt = train_test_split(Xb, yb, test_size=0.25, stratify=yb, random_state=0)
sc = StandardScaler(); opt = dict(loss='log_loss', alpha=0.01, random_state=0)
pl, av = SGDClassifier(**opt), SGDClassifier(average=True, **opt); seen, A1, A2 = [], [], []
for i in range(0, len(ya), 40):
    sc.partial_fit(Xa[i:i + 40])
    for c in (pl, av): c.partial_fit(sc.transform(Xa[i:i + 40]), ya[i:i + 40], classes=[0, 1])
    Z = sc.transform(Xt); seen.append(min(i + 40, len(ya))); A1.append(pl.score(Z, yt)); A2.append(av.score(Z, yt))
full = SGDClassifier(**opt).fit(sc.transform(Xa), ya).score(sc.transform(Xt), yt)
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.plot(seen, A1, 'o-', color=BLUE, ms=2.5, lw=1.1, label='partial_fit, plain')
ax.plot(seen, A2, 's-', color=OR, ms=2.5, lw=1.1, label='partial_fit, averaged')
ax.axhline(full, color=GREEN, ls='--', lw=0.9, label='fit, 10 epochs')
ax.set_ylim(0.84, 1.0); sty(ax, 'training observations seen', 'test accuracy'); ax.legend(fontsize=5.3, loc='lower right', handlelength=1.6)
fig.tight_layout(pad=0.2); fig.savefig(P('f67.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok', [round(a, 3) for a in A1][-1], round(full, 3))
