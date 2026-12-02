"""Figures 10.1-1, 10.2-1 (sidebar) and 10.7-1, 10.7-2."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from sklearn.datasets import load_wine, load_digits
from sklearn.neighbors import NearestCentroid
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
P = lambda n: os.path.join(HERE, 'png', n)
COL = [BLUE, OR, RED]; MK = ['o', 's', '^']
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
X = np.array([[1, 3], [2, 5], [4, 4], [5, 2], [7, 3], [8, 5]], float); y = np.array([0, 0, 1, 1, 2, 2]); z = np.array([3., 3.])
# ---- 10.1-1
m = NearestCentroid().fit(X, y); C = m.centroids_
gx, gy = np.meshgrid(np.linspace(0, 9, 400), np.linspace(0.5, 6.5, 300))
lab = m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
fig, ax = plt.subplots(figsize=(2.05, 1.65), dpi=300)
ax.contourf(gx, gy, lab, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(['#DCE8F8', '#FDEBD0', '#F6D5D0']))
ax.contour(gx, gy, lab, levels=[0.5, 1.5], colors=NAVY, linewidths=0.8)
for k in range(3):
    ax.plot(X[y == k, 0], X[y == k, 1], MK[k], ms=4, color=COL[k], mec='none')
    ax.plot(*C[k], MK[k], ms=8, mfc='none', mec=COL[k], mew=1.3)
for i, (a, b) in enumerate(X): ax.text(a + 0.18, b + 0.12, str(i + 1), fontsize=5.6, color=GREY)
for r, ls in [(1, ':'), (2, '--')]: ax.add_patch(Circle(z, r, fill=False, ec=NAVY, lw=0.7, ls=ls))
ax.plot(*z, '*', ms=7, color=NAVY); ax.text(z[0] + 0.25, z[1] - 0.6, r'$\mathbf{z}$', fontsize=7, color=NAVY)
ax.set_xlim(0, 9); ax.set_ylim(0.5, 6.5); ax.set_aspect('equal'); sty(ax, '$x_1$', '$x_2$')
fig.tight_layout(pad=0.2); fig.savefig(P('f101.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 10.2-1 shrinking paths of the tiny centroids
fig, ax = plt.subplots(figsize=(2.05, 1.5), dpi=300)
ths = np.linspace(0.001, 3.0, 300)
path = np.array([NearestCentroid(shrink_threshold=t).fit(X, y).centroids_ for t in ths])
for k in range(3):
    ax.plot(ths, path[:, k, 0], color=COL[k], lw=1.2, label=f'class {k}')
    ax.plot(ths, path[:, k, 1], color=COL[k], lw=1.0, ls='--')
ax.axvline(0.5, color=GREY, lw=0.5, ls=':')
sty(ax, r'threshold $\Delta$', 'shrunken centroid'); ax.set_xlim(0, 3)
ax.legend(fontsize=5.2, loc='upper right', handlelength=1.2, title='solid $x_1$, dashed $x_2$', title_fontsize=5.2)
fig.tight_layout(pad=0.2); fig.savefig(P('f102.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 10.7-1 wine deviation paths
w = load_wine()
Xtr, Xte, ytr, yte = train_test_split(w.data, w.target, test_size=0.3, stratify=w.target, random_state=0)
sc = StandardScaler().fit(Xtr); A = sc.transform(Xtr)
ths = np.linspace(0.0, 8.0, 161)
D = np.array([NearestCentroid(shrink_threshold=t if t > 0 else None).fit(A, ytr).deviations_ for t in ths])
fig, axs = plt.subplots(3, 1, figsize=(2.05, 3.1), dpi=300, sharex=True)
hl = {6: ('flavanoids', RED), 11: ('od280/od315', GREEN), 12: ('proline', BLUE)}
for k, ax in enumerate(axs):
    for j in range(13):
        c, lw = (hl[j][1], 1.1) if j in hl else ('#AAAAAA', 0.6)
        ax.plot(ths, D[:, k, j], color=c, lw=lw, label=hl[j][0] if (j in hl and k == 0) else None)
    ax.axhline(0, color='k', lw=0.4); ax.text(7.9, 6.0, f'cultivar {k}', fontsize=6.3, ha='right')
    sty(ax, r'threshold $\Delta$' if k == 2 else '', r"$d^{\prime}_{kj}$"); ax.set_ylim(-8, 8.5)
axs[0].legend(fontsize=5.0, loc='lower right', handlelength=1.0)
fig.tight_layout(pad=0.2, h_pad=0.3); fig.savefig(P('f107.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 10.7-2 digit centroids, mean and median
Xd, yd = load_digits(return_X_y=True)
fig, axs = plt.subplots(2, 10, figsize=(2.05, 0.62), dpi=300)
for k in range(10):
    for r, f in enumerate([np.mean, np.median]):
        ax = axs[r, k]; ax.imshow(f(Xd[yd == k], axis=0).reshape(8, 8), cmap='Greys', vmin=0, vmax=16)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color('#999999'); s.set_linewidth(0.3)
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, wspace=0.08, hspace=0.08)
fig.savefig(P('f1072.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
