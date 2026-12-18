"""Figures 7.1-1, 7.2-1, 7.2-2, 7.4-1, 7.7-1 and 7.7-2 (all in the sidebar)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from figstyle import *
from matplotlib.patches import Circle as Ci
import pandas as pd
import statsmodels.api as sm
from sklearn import cluster
from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from messages import update
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
X = np.array([[0,0],[1,0],[0,1],[1,1],[2,0],[3,0],[4,0],[5,0],[6,0],[5,1],[6,1],[3,2]], float)
# ---- 7.1-1: DBSCAN and affinity propagation on the twelve points
db = cluster.DBSCAN(eps=1.5, min_samples=4).fit(X); core = np.isin(np.arange(12), db.core_sample_indices_)
ap = cluster.AffinityPropagation(random_state=0).fit(X)
fig = plt.figure(figsize=(2.05, 2.75), dpi=300)
cols = [BLUE, GREEN, OR, PUR]
for r in range(2):
    ax = fig.add_axes([0.11, 0.56 - 0.47 * r, 0.86, 0.38])
    if r == 0:
        for i in [4, 6]: ax.add_patch(Ci(X[i], 1.5, fc='none', ec=GREY, lw=0.5, ls='--'))
        for i, (a, b) in enumerate(X):
            l = db.labels_[i]
            if l < 0: ax.plot(a, b, 'x', ms=4.5, color=RED, mew=1.0)
            elif core[i]: ax.plot(a, b, 'o', ms=4.6, color=cols[l])
            else: ax.plot(a, b, 'o', ms=4.6, mfc='white', mec=cols[l], mew=1.1)
        ax.set_title(r'DBSCAN, $\varepsilon=1.5$, $m=4$', fontsize=6.6, color=NAVY, pad=2)
    else:
        E = ap.cluster_centers_indices_
        for i, (a, b) in enumerate(X):
            e = E[ap.labels_[i]]
            if e != i: ax.annotate('', X[e], (a, b), arrowprops=dict(arrowstyle='-|>', lw=0.6, color=GREY, mutation_scale=5, shrinkA=2.5, shrinkB=3))
            ax.plot(a, b, 's' if e == i else 'o', ms=5.2 if e == i else 3.8, color=cols[ap.labels_[i]], mec=NAVY if e == i else 'none', mew=0.6)
        ax.set_title('affinity propagation, exemplars as squares', fontsize=6.6, color=NAVY, pad=2)
    for i, (a, b) in enumerate(X): ax.text(a + 0.13, b + 0.18, str(i + 1), fontsize=5.6, color=NAVY)
    ax.set_xlim(-0.8, 6.9); ax.set_ylim(-0.9, 2.8); ax.set_aspect('equal'); sty(ax, '$x_1$' if r else '', '$x_2$')
fig.savefig(P('f711.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.2-1: k-distance plot of the twelve points
kd = NearestNeighbors(n_neighbors=4).fit(X).kneighbors(X)[0][:, -1]; o = np.argsort(-kd, kind='stable')
fig, ax = plt.subplots(figsize=(2.05, 1.45), dpi=300)
ax.plot(np.arange(1, 13), kd[o], 'o-', ms=2.8, lw=0.9, color=BLUE)
for j, i in enumerate(o[:2]): ax.text(j + 1.35, kd[i] + 0.02, f'point {i + 1}', fontsize=5.8, color=NAVY, va='bottom')
ax.axhline(1.5, color=OR, lw=0.8, ls='--'); ax.text(12.2, 1.53, r'$\varepsilon=1.5$', fontsize=6, color=OR, ha='right', va='bottom')
ax.set_ylim(0.8, 2.55); ax.set_xticks([1, 4, 8, 12]); sty(ax, 'points, by decreasing $d_4$', r'$d_4(\mathbf{x}_i)$')
fig.tight_layout(pad=0.15); fig.savefig(P('f721.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.2-2: the two messages
fig, ax = plt.subplots(figsize=(2.05, 1.1), dpi=300); ax.set_xlim(0, 4.1); ax.set_ylim(0.2, 2.4); ax.axis('off')
pi, pk = (0.75, 1.15), (3.35, 1.15)
for (x, y), t, c in [(pi, '$i$', BLUE), (pk, '$k$', OR)]:
    ax.add_patch(Ci((x, y), 0.3, fc=c, ec=NAVY, lw=0.7)); ax.text(x, y, t, ha='center', va='center', fontsize=9, color='white')
ax.annotate('', (pk[0] - 0.33, 1.38), (pi[0] + 0.33, 1.38), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.0, mutation_scale=7))
ax.annotate('', (pi[0] + 0.33, 0.92), (pk[0] - 0.33, 0.92), arrowprops=dict(arrowstyle='-|>', color=OR, lw=1.0, mutation_scale=7))
ax.text(2.05, 1.5, 'responsibility $r(i,k)$', ha='center', va='bottom', fontsize=6.6, color=BLUE)
ax.text(2.05, 0.8, 'availability $a(i,k)$', ha='center', va='top', fontsize=6.6, color=OR)
ax.text(0.75, 2.05, 'data point', ha='center', fontsize=6.2, color=NAVY); ax.text(3.35, 2.05, 'candidate exemplar', ha='center', fontsize=6.2, color=NAVY)
fig.savefig(P('f722.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.4-1: evidence r(k,k) + a(k,k) of the six values (no tie-breaking noise)
x = np.array([0, 1, 3, 8, 9, 10.]); S = -(x[:, None] - x[None]) ** 2; np.fill_diagonal(S, np.median(S))
R = np.zeros((6, 6)); A = R.copy(); ev = []
for t in range(18): R, A = update(S, R, A, 0.5); ev.append(np.diag(R) + np.diag(A))
ev = np.array(ev)
fig, ax = plt.subplots(figsize=(2.05, 1.5), dpi=300)
for k, c in zip(range(6), ['#BBBBBB', BLUE, '#BBBBBB', '#BBBBBB', OR, '#BBBBBB']):
    ax.plot(np.arange(1, 19), ev[:, k], '-', lw=1.3 if k in (1, 4) else 0.7, color=c,
            label=f'$k={k+1}$ ($x={x[k]:g}$)' if k in (1, 4) else ('others' if k == 0 else None))
ax.axhline(0, color='black', lw=0.5); sty(ax, 'iteration', '$r(k,k)+a(k,k)$'); ax.legend(fontsize=5.6, handlelength=1.2, loc='center right', bbox_to_anchor=(1.0, 0.6))
fig.tight_layout(pad=0.15); fig.savefig(P('f741.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.7-1: macrodata, noise quarters of DBSCAN
d = sm.datasets.macrodata.load_pandas().data
g = 400 * np.log(d.realgdp).diff()
D = pd.DataFrame({'growth': g, 'infl': d.infl, 'unemp': d.unemp, 'tbill': d.tbilrate}).iloc[1:]
yr = (d.year + (d.quarter - 1) / 4).iloc[1:].values
lab = cluster.DBSCAN(eps=1.8, min_samples=8).fit(StandardScaler().fit_transform(D)).labels_
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.plot(yr, D.tbill, '-', color='#BBBBBB', lw=0.6, zorder=1)
ax.plot(yr[lab >= 0], D.tbill.values[lab >= 0], 'o', ms=1.6, color=BLUE, mec='none', label='in the cluster', zorder=2)
ax.plot(yr[lab < 0], D.tbill.values[lab < 0], 'x', ms=3.2, color=RED, mew=0.9, label=f'noise ({(lab < 0).sum()})', zorder=3)
sty(ax, 'year', 'Treasury bill rate (%)'); ax.legend(fontsize=5.6, handlelength=1, loc='upper right'); ax.set_xlim(1958, 2010)
fig.tight_layout(pad=0.15); fig.savefig(P('f771.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 7.7-2: the ten exemplars of the digits, ordered by their digit, with cluster sizes
Xd, yd = load_digits(return_X_y=True)
a = cluster.AffinityPropagation(preference=-50000, damping=0.9, random_state=0).fit(Xd)
E = a.cluster_centers_indices_; sz = np.bincount(a.labels_); o = np.argsort(yd[E])
fig, axs = plt.subplots(2, 5, figsize=(2.05, 1.05), dpi=300)
for ax, j in zip(axs.flat, o):
    ax.imshow(Xd[E[j]].reshape(8, 8), cmap='gray_r', interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color('#999999'); s.set_linewidth(0.4)
    ax.set_title(f'{sz[j]}', fontsize=5.6, pad=1.5, color=NAVY)
fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, wspace=0.12, hspace=0.3)
fig.savefig(P('f772.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
