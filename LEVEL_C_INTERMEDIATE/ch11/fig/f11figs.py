"""Figures 11.1-1, 11.2-1, 11.7-1 and 11.7-2 (sidebar)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from sklearn.ensemble import BaggingRegressor, BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.datasets import load_breast_cancer, load_diabetes
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.2); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
# ---- 11.1-1 one tree against 100 bagged trees
rs = np.random.RandomState(1); x = np.sort(rs.uniform(0, 6, 20)); y = np.sin(x) + rs.normal(0, 0.4, 20)
g = np.linspace(0, 6, 1201)
t = DecisionTreeRegressor(random_state=0).fit(x[:, None], y)
b = BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=0).fit(x[:, None], y)
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
for e in b.estimators_[:6]: ax.plot(g, e.predict(g[:, None]), color=BLUE, lw=0.35, alpha=0.45)
ax.plot(g, np.sin(g), ':', color=GREY, lw=0.9, label=r'$\sin x$')
ax.plot(g, t.predict(g[:, None]), color=RED, lw=0.8, label='one tree')
ax.plot(g, b.predict(g[:, None]), color=NAVY, lw=1.3, label='100 bagged trees')
ax.plot(x, y, 'o', ms=2.8, color=OR, mec='white', mew=0.3, zorder=5)
ax.legend(fontsize=5.2, handlelength=1.3, loc='lower left'); ax.set_ylim(-1.9, 1.9); sty(ax, '$x$', '$y$')
fin(fig, 'f1111.png')
# ---- 11.2-1 variance of an average against B
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300); Bs = np.arange(1, 101)
for rho, c in [(0.0, GREEN), (0.1, BLUE), (0.3, PUR), (0.6, RED)]:
    ax.plot(Bs, rho + (1 - rho) / Bs, color=c, lw=0.9, label=r'$\rho=%.1f$' % rho)
    ax.axhline(rho, color=c, lw=0.4, ls=':')
ax.set_xscale('log'); ax.set_ylim(0, 1.04); ax.legend(fontsize=5.2, handlelength=1.3, loc='upper right')
sty(ax, 'number of trees $B$', r'Var$\,\bar f_B\,/\,\sigma^2$')
fin(fig, 'f1121.png')
# ---- 11.7-1 OOB error against the number of trees, breast cancer
X, yc = load_breast_cancer(return_X_y=True); Bs = [10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300]
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for lab, mk, c in [('bagging', lambda B: BaggingClassifier(n_estimators=B, oob_score=True, random_state=0), GREY),
                   ('random forest', lambda B: RandomForestClassifier(n_estimators=B, oob_score=True, random_state=0), BLUE),
                   ('extra trees', lambda B: ExtraTreesClassifier(n_estimators=B, bootstrap=True, oob_score=True, random_state=0), RED)]:
    e = [1 - mk(B).fit(X, yc).oob_score_ for B in Bs]; ax.plot(Bs, 100 * np.array(e), 'o-', ms=1.8, lw=0.8, color=c, label=lab)
    print(lab, np.round(e, 4))
ax.set_xscale('log'); ax.legend(fontsize=5.2, handlelength=1.3); sty(ax, 'number of trees $B$', 'OOB error (%)')
fin(fig, 'f1171.png')
# ---- 11.7-2 importances
names = list(load_diabetes().feature_names) + ['noise_c', 'noise_b']
I = np.load(os.path.join(HERE, '..', 'verify', 'imp.npy')); o = np.argsort(I[:, 0])
fig, ax = plt.subplots(figsize=(2.05, 2.0), dpi=300); yy = np.arange(len(o))
ax.barh(yy + 0.2, I[o, 0], 0.38, color=BLUE, label='MDI')
ax.barh(yy - 0.2, I[o, 1] / I[:, 1].sum(), 0.38, color=OR, label='permutation (scaled)')
ax.set_yticks(yy); ax.set_yticklabels([names[j] for j in o], fontsize=6)
for k, j in enumerate(o):
    if names[j].startswith('noise'): ax.get_yticklabels()[k].set_color(RED)
ax.legend(fontsize=5.2, handlelength=1.2, loc='lower right'); sty(ax, 'importance (sums to 1)', '')
fin(fig, 'f1172.png')
print('ok')
