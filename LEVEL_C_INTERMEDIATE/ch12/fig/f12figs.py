"""Figures 12.1-1, 12.2-1, 12.2-2, 12.7-1 and 12.7-2 (sidebar)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.2); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
# ---- 12.1-1 ten points, three stumps and their vote
x = np.arange(1, 11.); y = np.array([1, 1, 1, -1, -1, -1, 1, 1, -1, -1])
st = [(3.5, 1, np.log(2)), (8.5, 1, 0.5 * np.log(13 / 3)), (6.5, -1, 0.5 * np.log(21 / 5))]
u = np.linspace(0.5, 10.5, 2001)
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.55), dpi=300, sharex=True, gridspec_kw={'height_ratios': [1, 1.25]})
ax = axs[0]
for k, ((t, s, a), c) in enumerate(zip(st, [BLUE, GREEN, PUR])):
    ax.plot(u, a * np.where(u <= t, s, -s) + 0.04 * (k - 1), color=c, lw=0.9, label=r'$\alpha_%d h_%d$' % (k + 1, k + 1))
ax.axhline(0, color=GRID, lw=0.5); ax.set_ylim(-0.95, 0.95); ax.legend(fontsize=5.4, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.2), handlelength=1.2, columnspacing=0.8)
sty(ax, '', 'stump')
ax = axs[1]; F = sum(a * np.where(u <= t, s, -s) for t, s, a in st)
ax.plot(u, F, color=NAVY, lw=1.2, label='$F_3(x)$'); ax.axhline(0, color=GRID, lw=0.5)
ax.scatter(x[y > 0], np.zeros(5) + 0.0, s=14, color=OR, zorder=5, label='$y=+1$', edgecolors='white', linewidths=0.4)
ax.scatter(x[y < 0], np.zeros(5) + 0.0, s=14, marker='s', color=BLUE, zorder=5, label='$y=-1$', edgecolors='white', linewidths=0.4)
ax.set_ylim(-1.0, 1.25); ax.set_xticks(range(1, 11)); ax.legend(fontsize=5.4, ncol=3, loc='upper center', handlelength=1.0, columnspacing=0.8)
sty(ax, '$x$', 'vote $F_3(x)$')
fin(fig, 'f1211.png')
# ---- 12.2-1 losses against the margin
m = np.linspace(-2, 2.5, 500)
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.plot(m, (m <= 0).astype(float), color=GREY, lw=1.0, label='0–1 loss')
ax.plot(m, np.exp(-m), color=RED, lw=1.1, label='exponential $e^{-yF}$')
ax.plot(m, np.log1p(np.exp(-2 * m)) / np.log(2), color=BLUE, lw=0.9, ls='--', label=r'logistic, $\log_2(1+e^{-2yF})$')
ax.set_ylim(0, 4); ax.legend(fontsize=5.2, loc='upper right', handlelength=1.6); sty(ax, 'margin $yF(x)$', 'loss')
fin(fig, 'f1221.png')
# ---- 12.2-2 learner weight against weighted error
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for K, c in [(2, NAVY), (3, GREEN), (10, PUR)]:
    e = np.linspace(0.005, 0.995, 600); a = np.log((1 - e) / e) + np.log(K - 1)
    ax.plot(e, a, color=c, lw=1.0, label='$K=%d$' % K); ax.plot([1 - 1 / K], [0], 'o', ms=2.6, color=c)
ax.axhline(0, color=GRID, lw=0.6); ax.set_ylim(-3, 6.5); ax.set_xlim(0, 1)
ax.legend(fontsize=5.6, handlelength=1.4, loc='upper right'); sty(ax, r'weighted error $\varepsilon$', r'SAMME weight $\alpha$')
fin(fig, 'f1222.png')
# ---- 12.7-1 breast cancer staged errors and the bound
X, yy = load_breast_cancer(return_X_y=True); Xa, Xb, ya, yb = train_test_split(X, yy, stratify=yy, random_state=0)
c = AdaBoostClassifier(n_estimators=500, random_state=0).fit(Xa, ya)
tr = [np.mean(p != ya) for p in c.staged_predict(Xa)]; te = [np.mean(p != yb) for p in c.staged_predict(Xb)]
e = c.estimator_errors_; b = np.cumprod(2 * np.sqrt(e * (1 - e))); M = np.arange(1, 501)
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.plot(M, b, color=GREY, lw=0.9, ls='--', label=r'bound $\prod 2\sqrt{\varepsilon(1-\varepsilon)}$')
ax.plot(M, tr, color=BLUE, lw=1.0, label='training error'); ax.plot(M, te, color=RED, lw=1.0, label='test error')
ax.set_xscale('log'); ax.set_ylim(0, 0.2); ax.legend(fontsize=5.2, handlelength=1.4, loc='upper right')
sty(ax, 'rounds $M$', 'error rate')
fin(fig, 'f1271.png')
# ---- 12.7-2 digits staged test accuracy for trees of several depths
X, yy = load_digits(return_X_y=True); Xa, Xb, ya, yb = train_test_split(X, yy, stratify=yy, random_state=0)
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300); out = []
for d, cc in [(1, GREY), (2, BLUE), (3, GREEN), (5, PUR)]:
    c = AdaBoostClassifier(DecisionTreeClassifier(max_depth=d), n_estimators=300, learning_rate=0.5, random_state=0).fit(Xa, ya)
    acc = [np.mean(p == yb) for p in c.staged_predict(Xb)]; out.append((d, acc[-1]))
    ax.plot(np.arange(1, len(acc) + 1), acc, color=cc, lw=0.9, label='depth %d' % d)
ax.set_ylim(0, 1); ax.legend(fontsize=5.4, handlelength=1.4, loc='lower right'); sty(ax, 'rounds $M$', 'test accuracy')
fin(fig, 'f1272.png')
print('cancer split final', tr[-1], te[-1], 'digits final', out)
