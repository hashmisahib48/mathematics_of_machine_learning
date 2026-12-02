"""Figures 9.1-1, 9.2-1, 9.2-2 and 9.7-1 (sidebar)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L, QuadraticDiscriminantAnalysis as Q
P = lambda n: os.path.join(HERE, 'png', n)
COL = [BLUE, OR, RED]
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
def ellipse(ax, m, S, c, r=1.0, **k):
    t = np.linspace(0, 2 * np.pi, 200); ev, V = np.linalg.eigh(S)
    E = m[:, None] + r * V @ (np.sqrt(ev)[:, None] * np.array([np.cos(t), np.sin(t)]))
    ax.plot(E[0], E[1], color=c, **k)
def fin(fig, n): fig.tight_layout(pad=0.2); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
X, Y = load_iris(return_X_y=True); A = X[:, 2:4]
# ---- 9.1-1 the eight flowers
rows = [50, 51, 52, 53, 100, 101, 102, 103]; x, t = A[rows], Y[rows] - 1; z = np.array([4.8, 1.8])
l = L().fit(x, t); q = Q().fit(x, t)
gx, gy = np.meshgrid(np.linspace(3.7, 6.3, 400), np.linspace(1.1, 2.7, 300)); G = np.c_[gx.ravel(), gy.ravel()]
fig, ax = plt.subplots(figsize=(2.05, 1.8), dpi=300)
ax.contour(gx, gy, l.decision_function(G).reshape(gx.shape), levels=[0], colors=NAVY, linewidths=1.0)
ax.contour(gx, gy, q.decision_function(G).reshape(gx.shape), levels=[0], colors=GREEN, linewidths=1.0, linestyles='--')
for k, c in enumerate([BLUE, RED]):
    S = np.cov(x[t == k].T, bias=True); ellipse(ax, x[t == k].mean(0), S, c, r=2, lw=0.6, ls=':')
    ax.plot(*x[t == k].T, 'os'[k], ms=3.4, color=c, mec='none')
ax.plot(*z, '*', ms=7, color=OR, mec=NAVY, mew=0.4); ax.annotate('flower 71', z, (5.25, 1.22), fontsize=6, arrowprops=dict(arrowstyle='-', lw=0.4, color=GREY))
ax.set_xlim(3.7, 6.3); ax.set_ylim(1.1, 2.7); sty(ax, 'petal length (cm)', 'petal width (cm)')
fin(fig, 'f91.png')
# ---- 9.2-1 LDA and QDA regions of the iris petals
fig, axs = plt.subplots(2, 1, figsize=(2.05, 3.3), dpi=300)
gx, gy = np.meshgrid(np.linspace(0.5, 7.3, 400), np.linspace(-0.1, 2.8, 300)); G = np.c_[gx.ravel(), gy.ravel()]
for ax, m, nm in zip(axs, [L(), Q()], ['LDA', 'QDA']):
    m.fit(A, Y); lab = m.predict(G).reshape(gx.shape)
    ax.contourf(gx, gy, lab, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(['#DCE8F8', '#FDEBD0', '#F6D5D0']))
    ax.contour(gx, gy, lab, levels=[0.5, 1.5], colors=NAVY, linewidths=0.9)
    for k, mk in zip(range(3), 'os^'):
        ax.plot(A[Y == k, 0], A[Y == k, 1], mk, ms=1.8, color=COL[k], alpha=0.8, mec='none')
        S = np.cov(A[Y == k].T, bias=True) if nm == 'QDA' else L(store_covariance=True).fit(A, Y).covariance_
        ellipse(ax, A[Y == k].mean(0), S, COL[k], r=2, lw=0.6, ls=':')
    ax.text(0.03, 0.95, nm, transform=ax.transAxes, fontsize=7.5, va='top', weight='bold', color=NAVY)
    ax.set_xlim(0.5, 7.3); ax.set_ylim(-0.1, 2.8); sty(ax, 'petal length (cm)', 'petal width (cm)')
fin(fig, 'f92.png')
# ---- 9.2-2 Fisher direction versus mean difference (versicolor, virginica)
B = A[50:]; b = Y[50:] - 1
lb = L().fit(B, b); m0, m1 = lb.means_; d = (m1 - m0) / np.linalg.norm(m1 - m0)
v = lb.scalings_[:, 0]; v = v / np.linalg.norm(v) * np.sign(v @ d)
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.3), dpi=300)
for ax, u, nm in zip(axs, [d, v], ['mean difference', 'Fisher direction']):
    p = B @ u; p0, p1 = p[b == 0], p[b == 1]
    J = (0.25 * (p1.mean() - p0.mean()) ** 2) / (0.5 * p0.var() + 0.5 * p1.var())
    bins = np.linspace(p.min(), p.max(), 26)
    ax.hist(p0, bins, color=BLUE, alpha=0.65); ax.hist(p1, bins, color=RED, alpha=0.65)
    ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.tick_params(labelsize=6.3, length=2.2)
    ax.set_xlabel(r'projection $\mathbf{u}^{\mathsf{T}}\mathbf{x}$ (cm)', fontsize=6.5, labelpad=1)
    ax.set_title(f'{nm}, $J={J:.2f}$', fontsize=7, pad=2)
    print(nm, 'J', round(J, 3), 'direction', u.round(3))
fin(fig, 'f93.png')
# ---- 9.7-1 wine in the two discriminant coordinates
Xw, yw = load_wine(return_X_y=True); Z = L().fit(Xw, yw).transform(Xw)
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
for k, mk in zip(range(3), 'os^'):
    ax.plot(Z[yw == k, 0], Z[yw == k, 1], mk, ms=2.2, color=COL[k], alpha=0.85, mec='none', label=f'cultivar {k}')
ax.legend(fontsize=5.6, loc='upper center', ncol=3, handlelength=0.8, columnspacing=0.6, bbox_to_anchor=(0.5, 1.12))
sty(ax, '$z_1$ (68.75 %)', '$z_2$ (31.25 %)')
fin(fig, 'f97.png')
print('ok')
