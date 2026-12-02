"""Figures 7.1-1, 7.2-1 (sidebar) and 7.7-1 (main column)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
P = lambda n: os.path.join(HERE, 'png', n)
COL = [BLUE, OR, RED]; NAMES = ['setosa', 'versicolor', 'virginica']
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 7.1-1 probabilities of the six-flower model
x = np.array([1.4, 1.4, 4.7, 4.5, 6.0, 5.1]); y = np.array([0, 0, 1, 1, 2, 2])
m = LogisticRegression(C=1.0, tol=1e-10).fit(x[:, None], y)
g = np.linspace(0, 7.5, 400); Pg = m.predict_proba(g[:, None])
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
for k in range(3): ax.plot(g, Pg[:, k], color=COL[k], lw=1.3, label=NAMES[k])
for xb in (3.168, 4.900): ax.axvline(xb, color=GREY, lw=0.6, ls=':')
for xi, yi in zip(x, y): ax.plot(xi, -0.06, 'o', ms=3.2, color=COL[yi], clip_on=False)
ax.set_ylim(-0.1, 1.02); ax.set_xlim(0, 7.5); sty(ax, 'petal length $x$ (cm)', 'probability $p_k$')
ax.legend(fontsize=5.6, loc='center left', handlelength=1.2, bbox_to_anchor=(0.0, 0.62))
fig.tight_layout(pad=0.2); fig.savefig(P('f71.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.2-1 regions of the iris petals
X, Y = load_iris(return_X_y=True); A = X[:, 2:4]
m = LogisticRegression(C=1.0).fit(A, Y)
gx, gy = np.meshgrid(np.linspace(0.5, 7.3, 400), np.linspace(-0.1, 2.8, 300))
G = np.c_[gx.ravel(), gy.ravel()]; lab = m.predict(G).reshape(gx.shape); pm = m.predict_proba(G).max(1).reshape(gx.shape)
fig, ax = plt.subplots(figsize=(2.05, 1.9), dpi=300)
ax.contourf(gx, gy, lab, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(['#DCE8F8', '#FDEBD0', '#F6D5D0']))
ax.contour(gx, gy, lab, levels=[0.5, 1.5], colors=NAVY, linewidths=0.9)
ax.contour(gx, gy, pm, levels=[0.9], colors=GREY, linewidths=0.5, linestyles='--')
for k, mk in zip(range(3), ['o', 's', '^']):
    ax.plot(A[Y == k, 0], A[Y == k, 1], mk, ms=2.0, color=COL[k], alpha=0.8, mec='none')
ax.set_xlim(0.5, 7.3); ax.set_ylim(-0.1, 2.8); sty(ax, 'petal length (cm)', 'petal width (cm)')
fig.tight_layout(pad=0.2); fig.savefig(P('f72.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.7-1 digit weights
Xd, yd = load_digits(return_X_y=True); Xd = Xd / 16.0
Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, stratify=yd, random_state=0)
ref = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit(Xtr, ytr)
W = ref.coef_; v = np.abs(W).max()
fig, axs = plt.subplots(2, 5, figsize=(3.25, 1.5), dpi=300)
for k, ax in enumerate(axs.ravel()):
    ax.imshow(W[k].reshape(8, 8), cmap='RdBu_r', vmin=-v, vmax=v); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'class {k}', fontsize=6.5, pad=1.5)
    for s in ax.spines.values(): s.set_visible(True); s.set_color('#999999'); s.set_linewidth(0.4)
fig.tight_layout(pad=0.15, w_pad=0.3, h_pad=0.4); fig.savefig(P('f77.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok', round(v, 3))
