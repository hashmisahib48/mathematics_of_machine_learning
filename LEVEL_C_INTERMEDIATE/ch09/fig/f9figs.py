"""Figures 9.1-1, 9.4-1, 9.7-1 and 9.7-2 (sidebar)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from sklearn import svm
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.2); fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
# ---- 9.1-1 XOR with the kernel boundary f = x1 x2
X = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float); y = np.array([1, 1, -1, -1])
m = svm.SVC(kernel='poly', degree=2, gamma=1, coef0=1, C=1).fit(X, y)
g = np.linspace(-2, 2, 301); A, B = np.meshgrid(g, g); F = m.decision_function(np.c_[A.ravel(), B.ravel()]).reshape(A.shape)
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
ax.contourf(A, B, F, levels=[-99, -1, 1, 99], colors=['#DCE8F8', '#FDEBD0', '#FBE0D0'], alpha=0.9)
ax.contour(A, B, F, levels=[0], colors=[NAVY], linewidths=1.1); ax.contour(A, B, F, levels=[-1, 1], colors=[NAVY], linewidths=0.6, linestyles='--')
for i, (p, c) in enumerate(zip(X, y)):
    ax.plot(*p, 'o' if c > 0 else 's', ms=5, color=OR if c > 0 else BLUE, mec='white', mew=0.4, zorder=4)
    ax.plot(*p, 'o', ms=9, mfc='none', mec=RED, mew=0.7, zorder=5)
    ax.text(p[0] + 0.16, p[1] + 0.14, str(i + 1), fontsize=6.3, color=NAVY, zorder=6)
ax.text(1.25, 1.75, '$x_1x_2=1$', fontsize=6, color=NAVY); ax.text(0.1, 0.08, '$f=0$', fontsize=6, color=NAVY)
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect('equal'); sty(ax, '$x_1$', '$x_2$')
fin(fig, 'f911.png')
# ---- 9.4-1 SVR tubes of Example 9.4-3
x = np.arange(4.); t = np.array([0, 2, 1, 3.])
fig, axs = plt.subplots(2, 1, figsize=(2.05, 2.7), dpi=300, sharex=True)
for ax, (eps, C) in zip(axs, [(1, 1), (0.5, 1)]):
    r = svm.SVR(kernel='linear', C=C, epsilon=eps, tol=1e-12).fit(x[:, None], t); w, b = r.coef_[0, 0], r.intercept_[0]
    u = np.linspace(-0.4, 3.4, 20); ax.fill_between(u, w * u + b - eps, w * u + b + eps, color='#FDEBD0')
    ax.plot(u, w * u + b, color=NAVY, lw=1.1); ax.plot(u, w * u + b + eps, '--', color=NAVY, lw=0.6); ax.plot(u, w * u + b - eps, '--', color=NAVY, lw=0.6)
    ax.plot(x, t, 'o', ms=4, color=OR, mec='white', mew=0.4, zorder=4)
    for i in r.support_: ax.plot(x[i], t[i], 'o', ms=8, mfc='none', mec=RED, mew=0.7, zorder=5)
    for i in range(4):
        f = w * x[i] + b
        if abs(t[i] - f) > eps + 1e-9: ax.plot([x[i], x[i]], [t[i], f + eps * np.sign(t[i] - f)], color=RED, lw=0.8)
        ax.text(x[i] + 0.12, t[i] - 0.05, str(i + 1), fontsize=6, color=NAVY, va='top')
    ax.set_title(r'$\varepsilon=%g$: $f=%s\,x+%s$' % (eps, '\\frac{1}{3}' if eps == 1 else '\\frac{2}{3}', '1' if eps == 1 else '\\frac{1}{2}'), fontsize=6.8, pad=2)
    ax.set_ylim(-1, 4); sty(ax, '$x$' if eps == 0.5 else '', '$y$')
fin(fig, 'f941.png')
# ---- 9.7-1 grid of C and gamma, tumors
bc = load_breast_cancer(); cv = StratifiedKFold(10, shuffle=True, random_state=0)
Cs, gs = [0.1, 1, 10, 100], [0.001, 0.01, 0.1, 1]
gr = GridSearchCV(make_pipeline(StandardScaler(), svm.SVC()), {'svc__C': Cs, 'svc__gamma': gs}, cv=cv).fit(bc.data, bc.target)
R = gr.cv_results_['mean_test_score'].reshape(len(Cs), len(gs)) * 100
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.imshow(R, cmap='Blues', vmin=55, vmax=100, origin='lower')
for i in range(4):
    for j in range(4): ax.text(j, i, '%.1f' % R[i, j], ha='center', va='center', fontsize=6, color='white' if R[i, j] > 90 else NAVY,
                               weight='bold' if (i, j) == (2, 1) else 'normal')
ax.set_xticks(range(4)); ax.set_xticklabels([str(v) for v in gs]); ax.set_yticks(range(4)); ax.set_yticklabels([str(v) for v in Cs])
for s in ax.spines.values(): s.set_visible(False)
sty(ax, r'$\gamma$', '$C$')
fin(fig, 'f971.png')
# ---- 9.7-2 Engel curve
en = sm.datasets.engel.load_pandas().data; xe, ye = en[['income']].values, en.foodexp.values
mm = make_pipeline(StandardScaler(), svm.SVR(C=1000, epsilon=50)).fit(xe, ye)
u = np.linspace(xe.min(), xe.max(), 300)[:, None]; fu = mm.predict(u)
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
ax.fill_between(u[:, 0], fu - 50, fu + 50, color='#FDEBD0', zorder=0)
sv = np.zeros(len(ye), bool); sv[mm[-1].support_] = True
ax.plot(xe[~sv, 0], ye[~sv], 'o', ms=1.6, color=GREY, mec='none', alpha=0.7, label='inside')
ax.plot(xe[sv, 0], ye[sv], 'o', ms=1.8, color=RED, mec='none', alpha=0.8, label='support vectors')
ax.plot(u[:, 0], fu, color=NAVY, lw=1)
b1, b0 = np.polyfit(xe[:, 0], ye, 1); ax.plot(u[:, 0], b0 + b1 * u[:, 0], ':', color=BLUE, lw=0.9, label='least squares')
sty(ax, 'income (Belgian francs)', 'food expenditure (francs)'); ax.legend(fontsize=5.2, handlelength=1, loc='upper left')
fin(fig, 'f972.png')
print('grid', np.round(R, 2))
