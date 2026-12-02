"""Figures 4.1-1, 4.2-1, 4.2-2 (sidebar) and 4.7-1 (main column)."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from sklearn.datasets import load_diabetes
from sklearn.linear_model import enet_path, lasso_path
from sklearn.preprocessing import StandardScaler
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 4.1-1 penalty contours: rho*|w|_1 + (1-rho)/2 |w|^2 = const (unit level)
fig, ax = plt.subplots(figsize=(2.05, 2.45), dpi=300)
t = np.linspace(0, 2 * np.pi, 721); u = np.c_[np.cos(t), np.sin(t)]
for rho, c, lab in [(1.0, RED, 'lasso, $\\rho=1$'), (0.5, BLUE, 'elastic net, $\\rho=0.5$'), (0.0, GREEN, 'ridge, $\\rho=0$')]:
    l1 = np.abs(u).sum(1); l2 = (u ** 2).sum(1)
    # radius s with rho*s*l1 + (1-rho)/2 s^2 l2 = level; level chosen so that the curve passes through (1,0)
    lev = rho + (1 - rho) / 2
    s = np.where(rho == 0, np.sqrt(lev / (0.5 * l2)), (-rho * l1 + np.sqrt((rho * l1) ** 2 + 2 * (1 - rho) * l2 * lev)) / np.maximum((1 - rho) * l2, 1e-12)) if rho < 1 else lev / l1
    ax.plot(s * u[:, 0], s * u[:, 1], color=c, lw=1.2, label=lab)
ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
ax.set_aspect('equal'); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
sty(ax, '$w_1$', '$w_2$'); fig.legend(*ax.get_legend_handles_labels(), fontsize=5.8, loc='lower center', ncol=1, handlelength=1.4, borderaxespad=0.1)
fig.tight_layout(pad=0.2, rect=(0, 0.25, 1, 1)); fig.savefig(P('f41.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 4.2-1 the update map
fig, ax = plt.subplots(figsize=(2.05, 1.8), dpi=300)
z = np.linspace(-3, 3, 301); v = 1.0; S = np.sign(z) * np.maximum(np.abs(z) - 1, 0)
ax.plot(z, z / v, color=GREY, lw=0.8, ls='--', label='least squares')
ax.plot(z, S / v, color=RED, lw=1.2, label='lasso, $\\lambda_2=0$')
ax.plot(z, z / (v + 1), color=GREEN, lw=1.2, label='ridge, $\\lambda_1=0$')
ax.plot(z, S / (v + 1), color=BLUE, lw=1.5, label='elastic net')
ax.axhline(0, color=GREY, lw=0.4); ax.axvline(0, color=GREY, lw=0.4)
ax.set_ylim(-2.2, 2.2); ax.set_xticks([-3, -1, 0, 1, 3]); sty(ax, '$z_j$', 'new $w_j$'); ax.legend(fontsize=5.4, loc='upper left', handlelength=1.4)
fig.tight_layout(pad=0.2); fig.savefig(P('f42.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 4.2-2 path of the thermometer data
X = np.array([[18, 18], [19, 19], [20, 20], [21, 22], [22, 21.]]); y = np.array([6, 9, 10, 11, 14.])
Xc, yc = X - X.mean(0), y - y.mean()
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.7), dpi=300, sharex=True)
for ax, rho, nm in [(axs[0], 1.0, 'lasso'), (axs[1], 0.5, 'elastic net, $\\rho=0.5$')]:
    a, c, _ = enet_path(Xc, yc, l1_ratio=rho, alphas=200, eps=1e-4, tol=1e-10, max_iter=100000)
    ax.plot(a, c[0], color=BLUE, lw=1.2, label='$w_1$'); ax.plot(a, c[1], color=OR, lw=1.2, label='$w_2$')
    ax.axhline(0, color=GREY, lw=0.4); ax.axvline(a[0], color=RED, lw=0.7, ls=':')
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_title(nm, fontsize=7, pad=2)
    ax.text(a[0] * 0.92, 2.05, '$\\alpha_{\\max}=%.1f$' % a[0], fontsize=6.0, color=RED, ha='left', va='top')
    ax.set_ylim(-0.8, 2.5); sty(ax, '', 'weight'); ax.legend(fontsize=5.8, loc='center left', handlelength=1.2)
axs[1].set_xlabel('$\\alpha$ (decreasing)', fontsize=7)
fig.tight_layout(pad=0.2, h_pad=0.4); fig.savefig(P('f43.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 4.7-1 diabetes paths, standardized features
d = load_diabetes(); Z = StandardScaler().fit_transform(d.data); yc = d.target - d.target.mean()
fig, axs = plt.subplots(1, 2, figsize=(3.2, 1.6), dpi=300, sharey=True)
for ax, (a, c, _), nm in [(axs[0], lasso_path(Z, yc, alphas=100), 'lasso'), (axs[1], enet_path(Z, yc, l1_ratio=0.5, alphas=100), 'elastic net, $\\rho=0.5$')]:
    for j in range(10):
        col = RED if d.feature_names[j] == 's1' else (PUR if d.feature_names[j] == 's2' else '#9AA5B4')
        ax.plot(a, c[j], color=col, lw=1.2 if col != '#9AA5B4' else 0.8)
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_title(nm, fontsize=7); ax.axhline(0, color=GREY, lw=0.4)
    ax.text(a[-1], c[4, -1], ' s1', color=RED, fontsize=6, va='center'); ax.text(a[-1], c[5, -1], ' s2', color=PUR, fontsize=6, va='center')
    sty(ax, '$\\alpha$', 'weight' if ax is axs[0] else '')
fig.tight_layout(pad=0.2, w_pad=0.6); fig.savefig(P('f47.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
