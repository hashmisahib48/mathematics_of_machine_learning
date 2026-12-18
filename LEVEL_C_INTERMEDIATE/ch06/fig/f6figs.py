"""Figures 6.1-1, 6.2-1, 6.4-1, 6.7-1 (sidebar) and 6.2-2, 6.7-2 (main column)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import Ellipse
from scipy.stats import norm
import statsmodels.api as sm
from sklearn.mixture import GaussianMixture as G
from sklearn.datasets import load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
def ell(ax, m, S, c, s=(1, 2), lw=0.9):
    w, V = np.linalg.eigh(S); ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    for k in s: ax.add_patch(Ellipse(m, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fc='none', ec=c, lw=lw, alpha=1.0 if k == 1 else 0.55))
x = np.array([0, 1, 2, 5, 8, 9.])
g = G(2, weights_init=[.5, .5], means_init=[[2], [8]], precisions_init=[[[.25]], [[.25]]]).fit(x[:, None])
# ---- 6.1-1 six points, mixture density
t = np.linspace(-2.5, 12, 500); w, m, v = g.weights_, g.means_.ravel(), g.covariances_.ravel()
fig, ax = plt.subplots(figsize=(2.05, 1.5), dpi=300)
c1, c2 = w[0] * norm.pdf(t, m[0], np.sqrt(v[0])), w[1] * norm.pdf(t, m[1], np.sqrt(v[1]))
ax.fill_between(t, c1, color=LB); ax.fill_between(t, c2, color='#FDEBD0')
ax.plot(t, c1, color=BLUE, lw=0.8, ls='--'); ax.plot(t, c2, color=OR, lw=0.8, ls='--'); ax.plot(t, c1 + c2, color=NAVY, lw=1.2, label='$p(x)$')
r2 = g.predict_proba(x[:, None])[:, 1]
for xi, ri in zip(x, r2): ax.plot(xi, -0.012, 'o', ms=4, color=OR if ri > 0.5 else BLUE, clip_on=False, zorder=4)
ax.plot(3, -0.012, 'D', ms=3.6, mfc='white', mec=NAVY, mew=0.8, clip_on=False, zorder=4)
ax.annotate('new value 3:\n$r_{1}=0.704$, $r_{2}=0.296$', (3, 0.003), (3.8, 0.2), fontsize=5.8, color=NAVY, arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY))
ax.text(m[0], w[0] * norm.pdf(m[0], m[0], np.sqrt(v[0])) + 0.012, '$\\pi_1\\mathcal{N}_1$', fontsize=6.3, color=BLUE, ha='center')
ax.text(m[1] + 1.6, 0.085, '$\\pi_2\\mathcal{N}_2$', fontsize=6.3, color=OR, ha='left')
ax.set_ylim(-0.025, 0.27); ax.set_xlim(-2.5, 12); sty(ax, '$x$', 'density'); ax.set_yticks([0, 0.1, 0.2])
fig.tight_layout(pad=0.2); fig.savefig(P('f611.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.2-1 Jensen lower bound as a function of mu_2
pi0, mu0, v0 = np.array([.5, .5]), np.array([2., 8.]), np.array([4., 4.])
def lj(pi, mu, v): return np.log(pi) + norm.logpdf(x[:, None], mu, np.sqrt(v))
J = np.exp(lj(pi0, mu0, v0)); R = J / J.sum(1, keepdims=True)
mus = np.linspace(4.5, 11, 300); ell_, bnd = [], []
for u in mus:
    mu = np.array([2., u]); L = lj(pi0, mu, v0); ell_.append(np.log(np.exp(L).sum(1)).sum()); bnd.append((R * (L - np.log(R))).sum())
ustar = R[:, 1] @ x / R[:, 1].sum()
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.plot(mus, ell_, color=NAVY, lw=1.3, label='$\\ell(\\theta)$')
ax.plot(mus, bnd, color=OR, lw=1.1, ls='--', label='bound $\\mathcal{L}(q^{(0)},\\theta)$')
i0 = np.argmin(abs(mus - 8)); ax.plot(8, ell_[i0], 'o', ms=3.5, color=NAVY)
L1 = lj(pi0, np.array([2., ustar]), v0); b1 = (R * (L1 - np.log(R))).sum(); e1 = np.log(np.exp(L1).sum(1)).sum()
ax.plot(ustar, b1, 'o', ms=3.5, color=OR); ax.plot(ustar, e1, 'o', ms=3.5, mfc='white', mec=NAVY)
ax.annotate('touch at $\\mu_2^{(0)}=8$', (8, ell_[i0]), (4.6, -14.65), fontsize=5.8, color=NAVY, arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY))
ax.annotate('maximum of\nthe bound', (ustar, b1), (8.3, -17.6), fontsize=5.8, color=OR, arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY))
ax.set_ylim(-19, -14.3); sty(ax, '$\\mu_2$ (other parameters at $\\theta^{(0)}$)', 'log-likelihood'); ax.legend(fontsize=5.6, loc='lower right', handlelength=1.8)
fig.tight_layout(pad=0.2); fig.savefig(P('f621.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.2-2 covariance types on the iris petals (main column)
Xi, yi = load_iris(return_X_y=True); A = Xi[:, 2:]
fig, axs = plt.subplots(1, 4, figsize=(4.4, 1.18), dpi=300, sharey=True)
for ax, ct in zip(axs, ['full', 'tied', 'diag', 'spherical']):
    gg = G(3, covariance_type=ct, n_init=5, random_state=0).fit(A); lab = gg.predict(A); o = np.argsort(gg.means_[:, 0]); cols = {o[0]: BLUE, o[1]: GREEN, o[2]: OR}
    for k in range(3):
        ax.plot(*A[lab == k].T, 'o', ms=1.3, color=cols[k], mec='none', alpha=0.8)
        S = {'full': lambda: gg.covariances_[k], 'tied': lambda: gg.covariances_, 'diag': lambda: np.diag(gg.covariances_[k]), 'spherical': lambda: gg.covariances_[k] * np.eye(2)}[ct]()
        ell(ax, gg.means_[k], S, cols[k], lw=0.7)
    ax.set_title(f'{ct}   BIC {gg.bic(A):.1f}', fontsize=6.4, pad=2); ax.set_xlim(0, 7.8); ax.set_ylim(-0.6, 3.3); ax.tick_params(labelsize=5.8, length=2)
    ax.set_xlabel('petal length (cm)', fontsize=6.2)
axs[0].set_ylabel('petal width (cm)', fontsize=6.2)
fig.tight_layout(pad=0.15, w_pad=0.3); fig.savefig(P('f622.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.4-1 log-likelihood per iteration
lb = np.array(g.lower_bounds_) * 6
fig, ax = plt.subplots(figsize=(2.05, 1.35), dpi=300)
ax.plot(range(len(lb)), lb, 'o-', ms=2.6, lw=1.0, color=BLUE)
ax.text(0.3, lb[0], f'{lb[0]:.4f}', fontsize=5.6, color=NAVY, va='center'); ax.text(1.3, lb[1] - 0.06, f'{lb[1]:.4f}', fontsize=5.6, color=NAVY, va='top'); ax.set_ylim(-15.2, -13.5)
ax.set_xticks(range(len(lb))); sty(ax, 'iteration $t$', '$\\ell(\\theta^{(t)})$')
fig.tight_layout(pad=0.2); fig.savefig(P('f641.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.7-1 iris BIC by type and K
fig, ax = plt.subplots(figsize=(2.05, 1.5), dpi=300)
for ct, c, mk in [('full', BLUE, 'o'), ('tied', GREEN, 's'), ('diag', OR, '^'), ('spherical', RED, 'v')]:
    b = [G(K, covariance_type=ct, n_init=5, random_state=0, tol=1e-6, max_iter=1000).fit(Xi).bic(Xi) for K in range(1, 7)]
    ax.plot(range(1, 7), b, marker=mk, ms=2.6, lw=0.9, color=c, label=ct)
sty(ax, 'number of components $K$', 'BIC'); ax.legend(fontsize=5.6, handlelength=1.6); ax.set_ylim(500, 1300)
fig.tight_layout(pad=0.2); fig.savefig(P('f671.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 6.7-2 wine on two PCs and macrodata regimes (main column)
Xw, yw = load_wine(return_X_y=True); Z = PCA(2).fit_transform(StandardScaler().fit_transform(Xw))
m_ = sm.datasets.macrodata.load_pandas().data; gdp = 400 * np.diff(np.log(m_.realgdp.values)); inf = m_.infl.values[1:]; M = np.c_[gdp, inf]
fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.75), dpi=300)
gw = G(3, n_init=5, random_state=0, tol=1e-6, max_iter=1000).fit(Z); o = np.argsort(gw.means_[:, 0]); cols = [BLUE, GREEN, OR]
lab = gw.predict(Z)
for j, k in enumerate(o):
    axs[0].plot(*Z[lab == k].T, 'o', ms=1.6, color=cols[j], mec='none', alpha=0.85); ell(axs[0], gw.means_[k], gw.covariances_[k], cols[j], lw=0.7)
sty(axs[0], 'first principal component', 'second principal component', 6.4); axs[0].set_title('wine, $K=3$, full', fontsize=6.6, pad=2)
gm = G(2, n_init=10, random_state=0, tol=1e-6, max_iter=1000).fit(M); hi = np.argmax(gm.means_[:, 1]); r = gm.predict_proba(M)[:, hi]
sc = axs[1].scatter(gdp, inf, c=r, cmap='coolwarm', s=4, vmin=0, vmax=1, lw=0)
for k, c in [(1 - hi, BLUE), (hi, RED)]: ell(axs[1], gm.means_[k], gm.covariances_[k], c, lw=0.7)
sty(axs[1], 'real GDP growth (% per year)', 'inflation (% per year)', 6.4); axs[1].set_title('macrodata, $K=2$; color = $r_{i,\\mathrm{turbulent}}$', fontsize=6.6, pad=2)
cb = fig.colorbar(sc, ax=axs[1], pad=0.02, fraction=0.05); cb.ax.tick_params(labelsize=5.5, length=1.5)
fig.tight_layout(pad=0.15, w_pad=0.6); fig.savefig(P('f672.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
