"""Figures 3.1-1, 3.2-1, 3.4-1, 3.7-1 to 3.7-3 (sidebar pictures; captions are added by sidecap.py)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd, statsmodels.api as sm
from sklearn.datasets import load_iris, load_wine, load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.2); fig.savefig(P(n), dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.03); plt.close(fig)
FL = [25, 29, 70, 82, 115, 135]; A = load_iris().data[np.array(FL) - 1][:, 2:4]
mu = A.mean(0); p = PCA().fit(A); v1, v2 = p.components_; z = p.transform(A)
# ---- 3.1-1 six flowers, the line of closest fit and the projections
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
t = np.linspace(-3.0, 3.0, 2); ax.plot(mu[0] + t * v1[0], mu[1] + t * v1[1], color=NAVY, lw=1.0)
t = np.linspace(-0.75, 0.75, 2); ax.plot(mu[0] + t * v2[0], mu[1] + t * v2[1], color=GREY, lw=0.7, ls='--')
for a, zz, f in zip(A, z[:, 0], FL):
    h = mu + zz * v1; ax.plot([a[0], h[0]], [a[1], h[1]], color=RED, lw=0.7)
    ax.plot(*h, 'o', ms=2.2, color=NAVY)
    off = {25: (0.1, -0.35), 29: (-0.1, 0.15), 70: (0.15, -0.35), 82: (-0.2, 0.2), 115: (-0.1, 0.12), 135: (0.1, -0.3)}[f]
    ax.text(a[0] + off[0], a[1] + off[1], str(f), fontsize=5.6, color=GREY, ha='right' if off[0] < 0 else 'left')
ax.plot(A[:, 0], A[:, 1], 'o', ms=3.6, color=BLUE, mec='none', zorder=4); ax.plot(*mu, '+', ms=7, color=OR, mew=1.3, zorder=5)
ax.text(5.55, 2.2, r'$\mathbf{v}_1$', fontsize=7.5, color=NAVY); ax.text(3.0, 1.75, r'$\mathbf{v}_2$', fontsize=7.5, color=GREY)
ax.set_xlim(0.8, 6.3); ax.set_ylim(-0.2, 2.7); ax.set_aspect('equal'); sty(ax, 'petal length (cm)', 'petal width (cm)')
fin(fig, 'f31.png')
# ---- 3.2-1 variance of the projection against the angle of the direction
S = np.cov(A.T); th = np.linspace(0, 180, 361); U = np.c_[np.cos(np.radians(th)), np.sin(np.radians(th))]
var = np.einsum('ij,jk,ik->i', U, S, U); a1 = np.degrees(np.arctan2(v1[1], v1[0]))
fig, ax = plt.subplots(figsize=(2.05, 1.35), dpi=300)
ax.plot(th, var, color=BLUE, lw=1.1); ax.axhline(np.trace(S) / 2, color=GRID, lw=0.6)
ax.plot(a1, p.explained_variance_[0], 'o', ms=3.5, color=OR); ax.plot(a1 + 90, p.explained_variance_[1], 'o', ms=3.5, color=OR)
ax.annotate(r'$\lambda_1=3.362$', (a1, p.explained_variance_[0]), (a1 + 22, 3.0), fontsize=6.3)
ax.annotate(r'$\lambda_2=0.133$', (a1 + 90, p.explained_variance_[1]), (a1 + 100, 0.9), fontsize=6.3)
ax.set_xticks([0, 24.3, 90, 114.3, 180]); ax.set_xticklabels(['0', '24.3', '90', '114.3', '180'])
ax.set_xlim(0, 180); ax.set_ylim(0, 3.7); sty(ax, r'angle of $\mathbf{v}$ (degrees)', r'$\mathbf{v}^{\mathsf{T}}S\mathbf{v}$ (cm$^2$)')
fin(fig, 'f32.png'); print('angle', a1)
# ---- 3.4-1 truncated SVD direction (through the origin) against PCA (through the mean)
w1 = np.array([0.953517, 0.301339])
fig, ax = plt.subplots(figsize=(2.05, 1.45), dpi=300)
t = np.linspace(0, 6.4, 2); ax.plot(t * w1[0], t * w1[1], color=RED, lw=1.0, label='truncated SVD')
t = np.linspace(-3.0, 3.0, 2); ax.plot(mu[0] + t * v1[0], mu[1] + t * v1[1], color=NAVY, lw=1.0, label='PCA')
ax.plot([0, mu[0]], [0, mu[1]], color=GREY, lw=0.6, ls=':')
ax.plot(A[:, 0], A[:, 1], 'o', ms=3.4, color=BLUE, mec='none', zorder=4); ax.plot(*mu, '+', ms=7, color=OR, mew=1.3, zorder=5)
ax.plot(0, 0, 'o', ms=3, color='k'); ax.legend(fontsize=5.8, loc='upper left', handlelength=1.3)
ax.set_xlim(-0.2, 6.3); ax.set_ylim(-0.2, 2.7); ax.set_aspect('equal'); sty(ax, 'petal length (cm)', 'petal width (cm)')
fin(fig, 'f34.png')
# ---- 3.7-1 digits: cumulative ratio and reconstructions of one image
X, y = load_digits(return_X_y=True); pd_ = PCA().fit(X); c = np.cumsum(pd_.explained_variance_ratio_)
fig = plt.figure(figsize=(2.05, 2.05), dpi=300); ax = fig.add_axes([0.2, 0.42, 0.76, 0.55])
ax.plot(range(1, 65), c, color=BLUE, lw=1.1)
for k, tau in [(21, 0.9), (29, 0.95)]:
    ax.plot([k, k], [0, c[k - 1]], color=GREY, lw=0.5, ls=':'); ax.plot([0, k], [c[k - 1]] * 2, color=GREY, lw=0.5, ls=':')
    ax.plot(k, c[k - 1], 'o', ms=3, color=OR); ax.text(k + 3, c[k - 1] - (0.16 if k == 21 else 0.1), f'$k={k}$', fontsize=6)
ax.set_xlim(0, 64); ax.set_ylim(0, 1.02); sty(ax, 'number of components $k$', 'cumulative ratio')
img = X[0]; ks = [2, 10, 21, 29]
for j, k in enumerate(ks + [64]):
    a = fig.add_axes([0.03 + j * 0.193, 0.02, 0.17, 0.17])
    q = PCA(k).fit(X) if k < 64 else None
    r = q.inverse_transform(q.transform(img[None]))[0] if q else img
    a.imshow(r.reshape(8, 8), cmap='gray_r', vmin=0, vmax=16); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color(GRID)
    a.set_title(f'k = {k}' if k < 64 else 'image', fontsize=6, pad=1.5)
fig.savefig(P('f371.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 3.7-2 wine, standardized, first two components
W, yw = load_wine(return_X_y=True); Zw = PCA(2).fit_transform(StandardScaler().fit_transform(W))
fig, ax = plt.subplots(figsize=(2.05, 1.8), dpi=300)
for k, (cc, mk) in enumerate(zip([BLUE, OR, RED], 'os^')):
    ax.plot(Zw[yw == k, 0], Zw[yw == k, 1], mk, ms=2.2, color=cc, alpha=0.85, mec='none', label=f'cultivar {k}')
ax.legend(fontsize=5.6, loc='upper center', ncol=3, handlelength=0.8, columnspacing=0.6, bbox_to_anchor=(0.5, 1.13))
sty(ax, '$z_1$ (36.2 %)', '$z_2$ (19.2 %)'); fin(fig, 'f372.png')
# ---- 3.7-3 macrodata: first component of the standardized growth rates
g = pd.read_csv(os.path.join(HERE, '..', 'data', 'macro_growth.csv'), index_col=0)
s = PCA(1).fit_transform(StandardScaler().fit_transform(g))[:, 0]
yr = np.array([int(i[:4]) + (int(i[-1]) - 1) / 4 for i in g.index])
fig, ax = plt.subplots(figsize=(2.05, 1.4), dpi=300)
ax.plot(yr, s, color=NAVY, lw=0.6); ax.axhline(0, color=GRID, lw=0.5)
for q in ['1975Q1', '1980Q2', '2008Q4']:
    i = list(g.index).index(q); ax.plot(yr[i], s[i], 'o', ms=2.6, color=RED); ax.text(yr[i] + (1.2 if q != '2008Q4' else -1.2), s[i] - 0.5, q, fontsize=5.6, color=RED, ha='left' if q != '2008Q4' else 'right')
ax.set_xlim(1958, 2010); sty(ax, 'year', 'score $z_1$'); fin(fig, 'f373.png')
print('ok')
