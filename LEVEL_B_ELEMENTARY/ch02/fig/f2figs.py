"""Sidebar figures of Chapter 2 (Level B), 2.05 in wide before captioning."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from scipy import stats
P = lambda n: os.path.join(HERE, 'png', n)
def fin(fig, n): fig.tight_layout(pad=0.3); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
t = np.linspace(0, 2 * np.pi, 400)
# 2.1-1 unit balls
fig, ax = plt.subplots(figsize=(2.05, 1.9), dpi=300)
ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=OR, lw=1.3, label=r'$\Vert\mathbf{w}\Vert_1=1$')
ax.plot(np.cos(t), np.sin(t), color=BLUE, lw=1.3, label=r'$\Vert\mathbf{w}\Vert_2=1$')
ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], color=GREEN, lw=1.3, label=r'$\Vert\mathbf{w}\Vert_\infty=1$')
ax.axhline(0, color=GRID, lw=0.6, zorder=0); ax.axvline(0, color=GRID, lw=0.6, zorder=0)
ax.set_aspect('equal'); ax.set_xlim(-1.3, 2.9); ax.set_ylim(-1.25, 1.25)
ax.legend(fontsize=6, loc='center right', handlelength=1.2, borderaxespad=0.1); sty(ax, '$w_1$', '$w_2$'); fin(fig, 'f211.png')
# 2.1-2 lasso and ridge constraint regions touched by the contours of a squared error
c = np.array([1.0, 1.4]); A = np.array([[1.0, 0.5], [0.5, 2.0]]); lam, V = np.linalg.eigh(A)
def ell(ax, lev, **kw):
    u = np.c_[np.cos(t), np.sin(t)] / np.sqrt(lam) * np.sqrt(lev); Pp = c + u @ V.T; ax.plot(Pp[:, 0], Pp[:, 1], **kw)
fig, axs = plt.subplots(1, 2, figsize=(2.05, 1.25), dpi=300)
s_ = np.linspace(0, 1, 2000)
regions = [np.r_[np.c_[1 - s_, s_], np.c_[-s_, 1 - s_], np.c_[-1 + s_, -s_], np.c_[s_, -1 + s_]], np.c_[np.cos(t), np.sin(t)]]
for ax, R, col, name in zip(axs, regions, [OR, BLUE], ['L1 penalty (lasso)', 'L2 penalty (ridge)']):
    ax.fill(R[:, 0], R[:, 1], color=col, alpha=0.25, lw=0); ax.plot(R[:, 0], R[:, 1], color=col, lw=1.1)
    q = np.einsum('ij,jk,ik->i', R - c, A, R - c); k = q.argmin()
    for lev in [0.05, 0.25, 0.6]: ell(ax, lev, color=GREY, lw=0.5, alpha=0.7)
    ell(ax, q[k], color=RED, lw=1.0); ax.plot(*c, 'o', color=NAVY, ms=2.5); ax.text(c[0] + 0.08, c[1] + 0.05, r'$\hat{\mathbf{w}}$', fontsize=7)
    ax.plot(*R[k], 'o', color=RED, ms=3.5, zorder=5)
    ax.axhline(0, color=GRID, lw=0.6, zorder=0); ax.axvline(0, color=GRID, lw=0.6, zorder=0)
    ax.set_aspect('equal'); ax.set_xlim(-1.2, 2.4); ax.set_ylim(-1.1, 2.4); ax.set_title(name.split(' (')[0], fontsize=6.3, color=NAVY, pad=2)
    ax.set_xticks([]); ax.set_yticks([]); ax.text(c[0] - 0.05, c[1] + 0.05, '', fontsize=6); print(name, 'touch', R[k].round(3))
fin(fig, 'f212.png')
# 2.2-1 |w| with subgradient lines, and soft thresholding
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.6), dpi=300)
w = np.linspace(-2, 2, 400); a.plot(w, np.abs(w), color=NAVY, lw=1.4)
for g, col in [(-0.6, BLUE), (0.0, GREEN), (0.8, OR)]: a.plot(w, g * w, color=col, lw=0.9, ls='--', label=f'slope {g:g}')
a.plot([0], [0], 'o', color=RED, ms=3); a.set_ylim(-1.3, 2.9); a.legend(fontsize=5.6, loc='upper center', handlelength=1.6, ncol=1, borderaxespad=0.0, labelspacing=0.2)
sty(a, '$w$', r'$|w|$')
z = np.linspace(-3, 3, 400); b.plot(z, z, color=GRID, lw=0.8, ls=':')
b.plot(z, np.sign(z) * np.maximum(np.abs(z) - 1, 0), color=RED, lw=1.4, label=r'$S_1(z)$, soft threshold')
b.plot(z, z / 2, color=BLUE, lw=1.0, ls='--', label=r'$z/2$, ridge')
b.axvspan(-1, 1, color=PINK, alpha=0.6, lw=0); b.legend(fontsize=5.8, loc='upper left', handlelength=1.6, borderaxespad=0.1)
b.set_ylim(-2.4, 3.0); sty(b, '$z$', 'minimizer $w$'); fin(fig, 'f221.png')
# 2.3-1 losses against the margin
fig, ax = plt.subplots(figsize=(2.05, 1.95), dpi=300); m = np.linspace(-2, 2.5, 500)
ax.plot(m, (m <= 0).astype(float), color=NAVY, lw=1.3, label='zero-one', drawstyle='steps-post')
ax.plot(m, np.maximum(0, 1 - m), color=OR, lw=1.1, label='hinge')
ax.plot(m, np.logaddexp(0, -m), color=BLUE, lw=1.1, label='logistic')
ax.plot(m, np.maximum(0, 1 - m) ** 2, color=RED, lw=1.1, label='squared hinge')
ax.plot(m, np.maximum(0, -m), color=GREEN, lw=1.1, ls='--', label='perceptron')
ax.set_ylim(-0.1, 3.2); ax.legend(fontsize=5.8, loc='upper right', handlelength=1.5, borderaxespad=0.1); sty(ax, 'margin $m = y\\,f(\\mathbf{x})$', 'loss'); fin(fig, 'f231.png')
# 2.4-1 softmax probabilities as one score varies
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300); z1 = np.linspace(-4, 6, 400)
Z = np.c_[z1, np.ones_like(z1), -np.ones_like(z1)]; Pm = np.exp(Z - Z.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
for k, col in enumerate([RED, BLUE, GREEN]): ax.plot(z1, Pm[:, k], color=col, lw=1.2, label=f'$p_{k + 1}$')
ax.axvline(2, color=GREY, lw=0.6, ls=':'); ax.legend(fontsize=6, loc='center right', borderaxespad=0.1); sty(ax, '$z_1$  ($z_2=1,\\ z_3=-1$)', 'probability'); fin(fig, 'f241.png')
# 2.5-1 smoothing
NA = np.array([3, 0, 1, 4.]); NB = np.array([0, 2, 5, 1.])
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.5), dpi=300, sharex=True)
for ax, Nn, lab in zip(axs, [NA, NB], ['class A', 'class B']):
    k = np.arange(4); ax.bar(k - 0.18, Nn / Nn.sum(), 0.36, color=GRID, ec=GREY, lw=0.5, label=r'$\alpha=0$')
    ax.bar(k + 0.18, (Nn + 1) / (Nn.sum() + 4), 0.36, color=BLUE, label=r'$\alpha=1$')
    ax.set_ylim(0, 0.7); ax.set_title(lab, fontsize=7, color=NAVY, pad=2); sty(ax, '', r'$\hat\theta_k$'); ax.legend(fontsize=5.8, loc='upper left', borderaxespad=0.1)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(['word 1', 'word 2', 'word 3', 'word 4']); fin(fig, 'f251.png')
# 2.6-1 five points, Gaussian contours and two test points
X = np.array([[1, 2], [2, 1], [3, 4], [4, 3], [5, 5.]]); mu = X.mean(0); S = np.cov(X.T); l2, Q = np.linalg.eigh(S)
fig, ax = plt.subplots(figsize=(2.05, 2.05), dpi=300)
for D in [1, 2, 3, 4]:
    E2 = mu + (np.c_[np.cos(t), np.sin(t)] * np.sqrt(l2) * D) @ Q.T; ax.plot(E2[:, 0], E2[:, 1], color=BLUE, lw=0.6, alpha=0.8)
    ax.text(*(mu + Q[:, 1] * np.sqrt(l2[1]) * D * np.array([1, 1]) * 0.0 + Q[:, 0] * np.sqrt(l2[0]) * D + np.array([0.12, 0.0])), rf'$\Delta={D}$', fontsize=5.3, color=BLUE) if D in (1, 4) else None
ax.plot(X[:, 0], X[:, 1], 'o', color=NAVY, ms=3)
ax.plot([5], [5], 's', color=GREEN, ms=4); ax.plot([5], [1], 's', color=RED, ms=4)
ax.text(5.15, 5.25, '(5, 5)', fontsize=6, color=GREEN); ax.text(5.15, 0.6, '(5, 1)', fontsize=6, color=RED)
ax.set_aspect('equal'); ax.set_xlim(-0.6, 6.6); ax.set_ylim(-0.6, 6.6); sty(ax, '$x_1$', '$x_2$'); fin(fig, 'f261.png')
# 2.7-1 the unit circle mapped by S
fig, ax = plt.subplots(figsize=(2.05, 2.05), dpi=300)
C = np.c_[np.cos(t), np.sin(t)]; SC = C @ S.T
ax.plot(C[:, 0], C[:, 1], color=GREY, lw=0.8, ls='--'); ax.plot(SC[:, 0], SC[:, 1], color=BLUE, lw=1.2)
q1 = np.array([1, 1]) / np.sqrt(2); q2 = np.array([-1, 1]) / np.sqrt(2); v = np.array([1.0, 0.0])
arr(ax, (0, 0), tuple(4.5 * q1), c=RED, lw=1.1, ms=7); arr(ax, (0, 0), tuple(q1), c=NAVY, lw=1.1, ms=6)
arr(ax, (0, 0), tuple(q2), c=NAVY, lw=1.1, ms=6); arr(ax, (0, 0), tuple(0.5 * q2), c=OR, lw=1.6, ms=6)
ax.text(1.9, 3.0, r'$S\mathbf{q}_1=4.5\,\mathbf{q}_1$', fontsize=6.2, color=RED, ha='right')
ax.text(-1.0, 0.95, r'$\mathbf{q}_2$', fontsize=6.5, color=NAVY, ha='right'); ax.text(0.75, 0.35, r'$\mathbf{q}_1$', fontsize=6.5, color=NAVY)
ax.text(-1.0, -0.5, r'$S\mathbf{q}_2=0.5\,\mathbf{q}_2$', fontsize=6.2, color=OR, ha='right')
ax.set_aspect('equal'); ax.set_xlim(-3.6, 3.6); ax.set_ylim(-3.6, 3.6); ax.axhline(0, color=GRID, lw=0.5, zorder=0); ax.axvline(0, color=GRID, lw=0.5, zorder=0)
sty(ax, '', ''); fin(fig, 'f271.png')
# 2.8-1 Lagrange: contours of u^T S u and the unit circle
fig, ax = plt.subplots(figsize=(2.05, 2.05), dpi=300)
g1, g2 = np.meshgrid(np.linspace(-1.6, 1.6, 300), np.linspace(-1.6, 1.6, 300)); F = S[0, 0] * g1 ** 2 + 2 * S[0, 1] * g1 * g2 + S[1, 1] * g2 ** 2
ax.contour(g1, g2, F, levels=[0.5, 1.5, 3, 4.5, 7], colors=BLUE, linewidths=0.55)
ax.plot(np.cos(t), np.sin(t), color=NAVY, lw=1.2)
for u, col, lab in [(np.array([1, 1]) / np.sqrt(2), RED, r'$\lambda=4.5$'), (np.array([-1, 1]) / np.sqrt(2), OR, r'$\lambda=0.5$')]:
    ax.plot(*u, 'o', color=col, ms=3.6, zorder=5); arr(ax, tuple(u), tuple(u + 0.45 * u), c=col, lw=1.0, ms=6)
    ax.text(*(u * 1.62 + np.array([-0.2 if u[0] < 0 else -0.35, 0.02])), lab, fontsize=6.2, color=col, bbox=dict(fc='white', ec='none', pad=0.5))
ax.set_aspect('equal'); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); sty(ax, '$u_1$', '$u_2$'); fin(fig, 'f281.png')
print('ok')
