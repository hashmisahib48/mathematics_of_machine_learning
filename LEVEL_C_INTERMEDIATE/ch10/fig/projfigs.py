"""Sidebar figures of Problems 10-1 to 10-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 10-1 sunspots: the data only, the six years of the table marked
d = sm.datasets.sunspots.load_pandas().data; yr = d.YEAR.values.astype(float); s = d.SUNACTIVITY.values
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.plot(yr, s, color=NAVY, lw=0.5); k = yr >= 2003
ax.plot(yr[k], s[k], 'o', ms=2.2, color=OR, mec='none'); ax.set_xlim(1695, 2015)
sty(ax, 'year', 'sunspot number')
fin(fig, 'pj1.png')
# ---- 10-2 strikes: histogram of the data, the six strikes of the table marked
st = sm.datasets.strikes.load_pandas().data; x = st.duration.values
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.hist(x, bins=np.arange(0, 230, 10), color=LGREY, ec='white', lw=0.4)
six = x[[0, 7, 20, 33, 45, 60]]
ax.plot(six, np.full(6, -0.6), '^', ms=2.6, color=OR, mec='none', clip_on=False)
ax.set_ylim(-1.2, None); ax.set_xlim(-5, 230)
sty(ax, 'duration (days)', 'number of strikes')
fin(fig, 'pj2.png')
# ---- 10-3 states: standardized poverty and murder rate, the five of the table labeled
sc = sm.datasets.statecrime.load_pandas().data; Z = StandardScaler().fit_transform(sc[['poverty', 'murder']])
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
ax.plot(*Z.T, 'o', ms=2, color=OR, mec='none')
for nm in ['District of Columbia', 'Mississippi', 'Louisiana', 'Maryland', 'Washington']:
    i = list(sc.index).index(nm); ax.text(Z[i, 0] + 0.12, Z[i, 1] + 0.1, 'DC' if nm.startswith('District') else nm, fontsize=5.4)
ax.set_xlim(-2.6, 3.3); ax.set_ylim(-1.6, 6)
ax.set_aspect('equal'); sty(ax, 'poverty (std.)', 'murder rate (std.)')
fin(fig, 'pj3.png')
print('ok')
