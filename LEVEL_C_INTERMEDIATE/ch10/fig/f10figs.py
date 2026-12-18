"""Figures 10.1-1, 10.2-1, 10.7-1 and 10.7-2 (sidebar)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KernelDensity
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.2); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
# ---- 10.1-1 weighted bumps (kernel ridge) and equal bumps (KDE)
x = np.array([1, 2, 4, 5, 7.]); y = np.array([2.0, 3.0, 1.0, 1.5, 3.5])
m = KernelRidge(alpha=0.1, kernel='rbf', gamma=0.5).fit(x[:, None], y); a = m.dual_coef_
u = np.linspace(-0.5, 10, 400)
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.75), dpi=300, sharex=True)
ax = axs[0]
for xi, ai in zip(x, a): ax.plot(u, ai * np.exp(-0.5 * (u - xi) ** 2), color=BLUE, lw=0.6, alpha=0.8)
ax.plot(u, m.predict(u[:, None]), color=NAVY, lw=1.2, label='kernel ridge $f$')
r = Ridge(alpha=0.1).fit(x[:, None], y); ax.plot(u, r.predict(u[:, None]), ':', color=GREY, lw=0.9, label='ridge line')
ax.plot(x, y, 'o', ms=3.6, color=OR, mec='white', mew=0.4, zorder=5)
ax.set_title(r'bumps $\alpha_i\,k(x_i,x)$ add up to $f$', fontsize=6.6, pad=2); ax.legend(fontsize=5.2, handlelength=1.2, loc='upper left', bbox_to_anchor=(0.0, 1.03))
ax.set_ylim(-0.3, 4.3); sty(ax, '', '$y$')
ax = axs[1]; h = 1.0
for xi in x: ax.plot(u, np.exp(-0.5 * ((u - xi) / h) ** 2) / (5 * np.sqrt(2 * np.pi) * h), color=BLUE, lw=0.6, alpha=0.8)
ax.plot(u, np.exp(KernelDensity(bandwidth=h).fit(x[:, None]).score_samples(u[:, None])), color=NAVY, lw=1.2)
ax.plot(x, np.zeros(5), '|', ms=6, color=OR, mew=1.2)
ax.set_title(r'equal bumps of mass $1/n$ add up to $\hat p$', fontsize=6.6, pad=2); sty(ax, '$x$', r'density $\hat p(x)$')
fin(fig, 'f1011.png')
# ---- 10.2-1 the six kernels in one dimension, h = 1
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300); t = np.linspace(-2.6, 2.6, 801)
for ker, c, ls in [('gaussian', NAVY, '-'), ('tophat', GREY, '-'), ('epanechnikov', RED, '-'), ('exponential', GREEN, '--'), ('linear', OR, '-'), ('cosine', PUR, ':')]:
    ax.plot(t, np.exp(KernelDensity(kernel=ker, bandwidth=1).fit([[0.0]]).score_samples(t[:, None])), color=c, lw=0.9, ls=ls, label=ker)
ax.legend(fontsize=5, handlelength=1.4, loc='upper right', bbox_to_anchor=(1.08, 1.05)); ax.set_ylim(0, 1.08); sty(ax, '$u = (x-x_i)/h$', r'$h\,K_h$')
fin(fig, 'f1021.png')
# ---- 10.7-1 diabetes grid of alpha and gamma
X, yv = load_diabetes(return_X_y=True); cv = KFold(10, shuffle=True, random_state=0)
As, Gs = [0.1, 0.3, 1, 3, 10, 30], [0.001, 0.003, 0.01, 0.03, 0.1]
gk = GridSearchCV(TransformedTargetRegressor(make_pipeline(StandardScaler(), KernelRidge(kernel='rbf')), transformer=StandardScaler()),
                  {'regressor__kernelridge__alpha': As, 'regressor__kernelridge__gamma': Gs}, cv=cv).fit(X, yv)
R = gk.cv_results_['mean_test_score'].reshape(len(As), len(Gs))
fig, ax = plt.subplots(figsize=(2.05, 1.95), dpi=300)
ax.imshow(R, cmap='Blues', vmin=0, vmax=0.55, origin='lower', aspect='auto'); bi = np.unravel_index(np.argmax(R), R.shape)
for i in range(len(As)):
    for j in range(len(Gs)): ax.text(j, i, '%.3f' % R[i, j], ha='center', va='center', fontsize=5.4, color='white' if R[i, j] > 0.35 else NAVY, weight='bold' if (i, j) == bi else 'normal')
ax.set_xticks(range(len(Gs))); ax.set_xticklabels([str(v) for v in Gs], fontsize=5.6); ax.set_yticks(range(len(As))); ax.set_yticklabels([str(v) for v in As])
for s in ax.spines.values(): s.set_visible(False)
sty(ax, r'$\gamma$', r'$\lambda$ (alpha)')
fin(fig, 'f1071.png')
# ---- 10.7-2 Nile flows, three bandwidths
v = sm.datasets.nile.load_pandas().data.volume.values; g = np.linspace(350, 1500, 600)
hs = KernelDensity(bandwidth='silverman').fit(((v - v.mean()) / v.std())[:, None]).bandwidth_ * v.std()
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for h, c, ls, lab in [(40, RED, '-', '$h=40$'), (hs, NAVY, '-', '$h=%.0f$ (silverman)' % hs), (85, GREEN, '--', '$h=85$ (CV)')]:
    ax.plot(g, 1e3 * np.exp(KernelDensity(bandwidth=h).fit(v[:, None]).score_samples(g[:, None])), color=c, lw=0.9, ls=ls, label=lab)
ax.plot(v, np.full(len(v), -0.08), '|', ms=3, color=GREY, mew=0.5)
ax.legend(fontsize=5, handlelength=1.4, loc='upper right'); ax.set_ylim(-0.2, 3.3)
sty(ax, r'annual flow ($10^8$ m$^3$)', r'density $\times 10^3$')
fin(fig, 'f1072.png')
print('grid', np.round(R, 3), 'silverman h', hs)
