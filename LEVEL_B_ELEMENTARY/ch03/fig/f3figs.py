"""Figures of Chapter 3 (sidebar size): lasso path of the deliveries, soft thresholding, geometry,
coordinate descent on the contours of J, and the diabetes path with its cross-validation curve."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from figstyle import *
from lasso import Lasso
from cd_tools import soft_threshold
warnings.simplefilter('ignore')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl, fs=7.5):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.8, length=2.2)
x1 = np.array([2, 4, 5, 7, 9.]); x2 = np.array([1, 2, 1, 3, 2.]); x3 = np.array([20, 24, 22, 19, 23.]); y = np.array([14, 23, 24, 35, 38.])
# ---- 3.1-1: weights of the three features against alpha
X3 = np.c_[x1, x2, x3]; al = np.linspace(0.0, 4.0, 161); al[0] = 0.002
W = np.array([Lasso(a, tol=1e-10, max_iter=100000).fit(X3, y).coef_ for a in al])
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
for j, (c, lab) in enumerate([(BLUE, 'distance'), (OR, 'stops'), (RED, 'temperature')]):
    ax.plot(al, W[:, j], color=c, lw=1.4, label=lab)
ax.axhline(0, color=GREY, lw=0.5)
for a in [0.5, 2.0]: ax.axvline(a, color=GREY, lw=0.6, ls=':')
ax.legend(fontsize=6.3, loc='center right', handlelength=1.4); ax.set_xlim(0, 4); ax.set_ylim(-0.4, 3.8)
sty(ax, r'penalty $\alpha$', 'weight (min per unit)')
fin(fig, 'f31.png')
# ---- 3.2-1: soft thresholding
z = np.linspace(-4, 4, 401); a = 1.5
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
ax.axvspan(-a, a, color=LB, lw=0)
ax.plot(z, z, color=GREY, lw=0.9, ls='--', label=r'least squares, $c/s$')
ax.plot(z, z / (1 + 2 * a), color=GREEN, lw=1.1, label=r'penalty $\alpha w^2$')
ax.plot(z, [soft_threshold(t, a) for t in z], color=RED, lw=1.6, label=r'lasso, $S(c,\alpha)/s$')
ax.text(0, -3.55, r'$|c|\leq\alpha$:  $w=0$', ha='center', fontsize=6.6, color=NAVY)
ax.legend(fontsize=6.0, loc='upper left', handlelength=1.6); ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
ax.set_xticks([-a, 0, a]); ax.set_xticklabels([r'$-\alpha$', '0', r'$\alpha$']); ax.set_yticks([])
sty(ax, r'$c$ (with $s=1$)', r'weight $w$')
fin(fig, 'f32.png')
# ---- 3.2-2: geometry, diamond and disc
H = np.array([[1.0, 0.55], [0.55, 0.7]]); w0 = np.array([2.2, 0.9])
Q = lambda W1, W2: H[0, 0] * (W1 - w0[0]) ** 2 + 2 * H[0, 1] * (W1 - w0[0]) * (W2 - w0[1]) + H[1, 1] * (W2 - w0[1]) ** 2
def l1sol(lam):
    w = np.zeros(2)
    for _ in range(2000):
        for j in range(2):
            rho = (H[j] @ w0) - H[j, 1 - j] * w[1 - j]; w[j] = soft_threshold(rho, lam / 2) / H[j, j]
    return w
wl = l1sol(1.6); t = np.abs(wl).sum()
wr = np.linalg.solve(H + 0.8 * np.eye(2), H @ w0); rad = np.hypot(*wr)
g = np.linspace(-1.6, 3.4, 300); G1, G2 = np.meshgrid(g, g); ZZ = Q(G1, G2)
fig, axs = plt.subplots(1, 2, figsize=(2.05, 1.12), dpi=300)
for ax, sol, kind in [(axs[0], wl, 'L1'), (axs[1], wr, 'L2')]:
    ax.axhline(0, color=GREY, lw=0.4); ax.axvline(0, color=GREY, lw=0.4)
    lev = Q(*sol); ax.contour(G1, G2, ZZ, levels=[lev * 0.25, lev * 0.6, lev], colors=[BLUE], linewidths=[0.5, 0.5, 0.9])
    if kind == 'L1': ax.fill([t, 0, -t, 0], [0, t, 0, -t], color=OR, alpha=0.45, lw=0.8, ec=OR)
    else: ax.add_patch(Circle((0, 0), rad, fc=OR, alpha=0.45, ec=OR, lw=0.8))
    ax.plot(*w0, 'o', ms=2.2, color=BLUE); ax.plot(*sol, 'o', ms=3, color=RED, zorder=5)
    ax.set_xlim(-1.6, 3.2); ax.set_ylim(-1.6, 3.2); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('$w_1$', fontsize=7, labelpad=1); ax.set_ylabel('$w_2$', fontsize=7, labelpad=1)
    ax.set_title('lasso' if kind == 'L1' else 'ridge', fontsize=7, pad=2)
fig.tight_layout(pad=0.2, w_pad=0.5); fig.savefig(os.path.join(HERE, 'png', 'f33.png'), dpi=300, facecolor='white'); plt.close(fig)
print('geometry: lasso solution', wl.round(4), 'ridge', wr.round(4))
# ---- 3.4-1: coordinate descent on the contours of J, deliveries, alpha = 1
X = np.c_[x1, x2]; Xc = X - X.mean(0); yc = y - y.mean(); n = 5; s = (Xc ** 2).sum(0) / n
J = lambda a, b: ((yc[:, None, None] - Xc[:, 0, None, None] * a - Xc[:, 1, None, None] * b) ** 2).sum(0) / (2 * n) + np.abs(a) + np.abs(b)
A1, A2 = np.meshgrid(np.linspace(3.18, 3.46, 300), np.linspace(-0.06, 0.5, 300)); ZJ = J(A1, A2)
w = np.zeros(2); r = yc.copy(); pts = [w.copy()]
for k in range(6):
    for j in range(2):
        rho = Xc[:, j] @ r / n + s[j] * w[j]; new = soft_threshold(rho, 1.0) / s[j]; r -= (new - w[j]) * Xc[:, j]; w[j] = new; pts.append(w.copy())
P = np.array(pts)
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.contour(A1, A2, ZJ, levels=4.70038 + np.array([0.0002, 0.001, 0.003, 0.0065, 0.012, 0.02]), colors=[BLUE], linewidths=0.5)
ax.axhline(0, color=GREY, lw=0.5)
ax.plot(P[1:, 0], P[1:, 1], color=RED, lw=0.9); ax.plot(P[1:, 0], P[1:, 1], 'o', ms=2.0, color=RED)
ax.plot(3.3080, 0.3346, '*', ms=6, color=NAVY, zorder=5)
ax.annotate('sweep 1', (P[2, 0], P[2, 1]), xytext=(3.40, 0.08), fontsize=6.3, color=RED, arrowprops=dict(arrowstyle='-', lw=0.5, color=RED))
ax.set_xlim(3.18, 3.46); ax.set_ylim(-0.06, 0.5); ax.set_xticks([3.2, 3.3, 3.4])
sty(ax, r'$w_1$ (min per km)', r'$w_2$ (min per stop)')
fin(fig, 'f34.png')
# ---- 3.7-1: diabetes, path and cross-validation curve (standardized features, training part)
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LassoCV, lasso_path
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
d = load_diabetes(); Xa, Xb, ya, yb = train_test_split(d.data, d.target, test_size=0.25, random_state=0)
Z = StandardScaler().fit_transform(Xa)
cv = LassoCV(cv=KFold(5, shuffle=True, random_state=0)).fit(Z, ya)
al, coefs, _ = lasso_path(Z - Z.mean(0), ya - ya.mean(), alphas=cv.alphas_)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(2.05, 2.75), dpi=300, sharex=True)
cols = [GREY, PUR, BLUE, TEAL, GREEN, '#8C564B', MAG, '#999999', RED, OR]
for k in range(10): a1.plot(al, coefs[k], color=cols[k], lw=0.9)
for k in [2, 8, 3, 6, 4]:
    a1.text(al[-1] / 1.2, coefs[k, -1], d.feature_names[k], fontsize=5.6, color=cols[k], va='center', ha='right')
a1.axvline(cv.alpha_, color=NAVY, lw=0.6, ls='--'); a1.set_xscale('log'); a1.set_xlim(al[-1] / 9, al[0] * 1.2)
sty(a1, '', 'weight', 7)
m = cv.mse_path_.mean(1); a2.plot(cv.alphas_, m, color=RED, lw=1.1); a2.axvline(cv.alpha_, color=NAVY, lw=0.6, ls='--')
a2.set_xscale('log'); sty(a2, r'penalty $\alpha$ (log scale)', 'CV mean squared error', 7)
fin(fig, 'f37.png')
print('cv alpha', cv.alpha_, 'mse min', m.min().round(1))
