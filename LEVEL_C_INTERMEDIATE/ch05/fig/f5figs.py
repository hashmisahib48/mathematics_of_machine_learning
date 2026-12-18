"""Figures 5.1-1 (sidebar), 5.2-1 (sidebar), 5.7-1 and 5.7-2 (main column)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from figstyle import *
import pandas as pd
import statsmodels.api as sm
from sklearn import cluster
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from kmtools import kmeans_plusplus
from mbstep import minibatch_step
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
X = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [8, 0], [10, 6], [12, 0]], float)
# ---- 5.1-1: the seven points, bisected by the two strategies
fig = plt.figure(figsize=(2.05, 2.6), dpi=300)
for r, (lab, ttl) in enumerate([([0, 0, 0, 0, 1, 2, 1], 'biggest_inertia, $J_3=16$'), ([0, 1, 0, 1, 2, 2, 2], 'largest_cluster, $J_3=36$')]):
    ax = fig.add_axes([0.13, 0.555 - 0.43 * r, 0.84, 0.36])
    cols = [BLUE, OR, GREEN]
    for i, (a, b) in enumerate(X):
        ax.plot(a, b, 'o', ms=4.2, color=cols[lab[i]]); ax.text(a + 0.35, b + 0.35, str(i + 1), fontsize=6.3, color=NAVY)
    ax.plot([5, 5], [-1, 7], color=GREY, lw=0.8, ls='--')
    if r == 0: ax.plot([7.3, 12.7], [3, 3], color=GREY, lw=0.8, ls=':')
    else: ax.plot([1, 1], [-1, 3], color=GREY, lw=0.8, ls=':')
    ax.set_xlim(-1, 13.5); ax.set_ylim(-1, 7.2); ax.set_aspect('equal'); sty(ax, '$x_1$' if r else '', '$x_2$')
    if r == 0: ax.set_xticklabels([])
    ax.set_title(ttl, fontsize=6.6, color=NAVY, pad=2)
fig.savefig(P('f511.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 5.2-1: batch inertia and its smoothed value, digits, b = 100, seed 0 (the loop of Listing 5.2)
Xd, yd = load_digits(return_X_y=True); n, K, b = len(Xd), 10, 100
rng = np.random.RandomState(0); m = 3 * b
rng.randint(0, n, m); S = Xd[rng.randint(0, n, m)]
C = kmeans_plusplus(S, K, rng)[0]; N = np.zeros(K); a = min(2 * b / (n + 1), 1)
Js, Ss, ewa, best, bad, seen = [], [], None, None, 0, 0
for t in range(100 * n // b):
    B = Xd[rng.choice(n, b, p=np.full(n, 1 / n))]
    seen = 0 if seen + b >= 10 * K or min(N) == 0 else seen + b
    J = minibatch_step(B, C, N, rng, seen == 0, 0.01) / b; Js.append(J)
    if t == 0: Ss.append(np.nan); continue
    ewa = J if ewa is None else ewa * (1 - a) + J * a; Ss.append(ewa)
    if best is None or ewa < best: best, bad, tb = ewa, 0, t
    else: bad += 1
    if bad >= 10: break
print('steps', t + 1, 'best at step', tb + 1, 'alpha', round(a, 4))
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
st = np.arange(1, len(Js) + 1)
ax.plot(st, Js, '-', lw=0.6, color='#AAAAAA', label=r'$\bar J_t$ (one batch)')
ax.plot(st, Ss, '-', lw=1.2, color=BLUE, label='$s_t$ (smoothed)')
ax.axvline(tb + 1, color=OR, lw=0.8, ls='--'); ax.axvline(t + 1, color=RED, lw=0.8, ls=':')
ax.text(tb + 0.5, ax.get_ylim()[1] * 0.995, 'best', fontsize=5.8, color=OR, ha='right', va='top')
ax.text(t + 0.5, ax.get_ylim()[1] * 0.995, 'stop', fontsize=5.8, color=RED, ha='right', va='top')
sty(ax, 'step $t$', 'inertia per digit'); ax.legend(fontsize=5.6, loc='upper center', bbox_to_anchor=(0.5, 0.88), handlelength=1.5)
fig.tight_layout(pad=0.15); fig.savefig(P('f521.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 5.7-1: digits, inertia against the number of distances
R = pd.read_csv(os.path.join(HERE, '..', 'verify', 'digits_cost.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
for (m_, c_, mk, lb) in [('KMeans', NAVY, 'o', 'KMeans'), ('MB1024', BLUE, 's', 'mini-batch, b = 1024'), ('MB100', OR, '^', 'mini-batch, b = 100'), ('Bis', GREEN, 'D', 'bisecting')]:
    r = R[R.m == m_]; ax.plot(r.dist / 1e3, r.J / 1e6, mk, ms=2.8, color=c_, mec='none', label=lb)
ax.set_xscale('log'); sty(ax, 'distances computed (thousands)', 'inertia $J$ / $10^6$')
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400])); ax.xaxis.set_major_formatter(FixedFormatter(['50', '100', '200', '400']))
ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylim(1.16, 1.31)
ax.legend(fontsize=5.3, handlelength=0.8, loc='upper center', ncol=2, columnspacing=0.6, borderaxespad=0.2)
fig.tight_layout(pad=0.15); fig.savefig(P('f571.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 5.7-2: macrodata, the four bisecting clusters over time
d = sm.datasets.macrodata.load_pandas().data
g = 400 * np.log(d.realgdp).diff()
D = pd.DataFrame({'growth': g, 'infl': d.infl, 'unemp': d.unemp, 'tbilrate': d.tbilrate}).iloc[1:]
yr = (d.year + (d.quarter - 1) / 4).iloc[1:].values
Zm = StandardScaler().fit_transform(D)
lab = cluster.BisectingKMeans(4, random_state=0).fit(Zm).labels_
fig, ax = plt.subplots(figsize=(2.05, 1.9), dpi=300)
names = ['inflation 10.2 %', 'unemployment 8.4 %', 'growth 4.5 %', 'growth 1.7 %']
cols = [RED, PUR, BLUE, GREEN]
ax.plot(yr, D.infl, '-', color='#BBBBBB', lw=0.5, zorder=1)
for k in range(4):
    s_ = lab == k; ax.plot(yr[s_], D.infl.values[s_], 'o', ms=1.8, color=cols[k], mec='none', label=names[k], zorder=2)
sty(ax, 'year', 'inflation (%)'); ax.legend(fontsize=5.3, ncol=2, loc='upper center', handlelength=0.6, columnspacing=0.5, bbox_to_anchor=(0.5, 1.3), frameon=False)
ax.set_xlim(1958, 2010)
fig.tight_layout(pad=0.15); fig.savefig(P('f572.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
