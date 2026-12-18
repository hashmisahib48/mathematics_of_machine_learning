"""Sidebar figures of Problems 9-1 to 9-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd, statsmodels.api as sm
from sklearn import svm
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
D = lambda f: os.path.join(HERE, '..', 'data', f)
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 9-1 wine, the data (no fitted regions: parts (c)-(f) ask for them)
wi = load_wine(); j = [list(wi.feature_names).index(c) for c in ['alcohol', 'flavanoids']]
Z = StandardScaler().fit_transform(wi.data[:, j]); y = wi.target; T = pd.read_csv(D('p9_1_wines.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.85), dpi=300)
for k, c, mk in [(0, RED, 'o'), (1, BLUE, 's'), (2, GREEN, '^')]:
    ax.plot(*Z[y == k].T, mk, ms=1.8, color=c, mec='none', alpha=0.85, label=f'cultivar {k}')
ax.plot(T.z_alc, T.z_flav, 'o', ms=5, mfc='none', mec='black', mew=0.7)
off = {170: (-0.55, -0.45), 59: (0.16, -0.05), 70: (-0.5, 0.1)}
for _, r in T.iterrows(): dx, dy = off.get(int(r.wine), (0.12, 0.12)); ax.text(r.z_alc + dx, r.z_flav + dy, str(int(r.wine)), fontsize=5.6)
ax.set_xlim(-3, 3.2); ax.set_ylim(-2.2, 3.2); sty(ax, 'alcohol (std.)', 'flavanoids (std.)'); ax.legend(fontsize=5, handlelength=0.8, loc='upper left')
fin(fig, 'pj1.png')
# ---- 9-2 spector, the data (no decision values or probabilities: part (b) asks for them)
sp = sm.datasets.spector.load_pandas().data; ys = sp.GRADE.values; T2 = pd.read_csv(D('p9_2_students.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for g, c, lab in [(1, OR, 'improved'), (0, BLUE, 'not improved')]:
    for psi, mk in [(0, 'o'), (1, '^')]:
        k = (ys == g) & (sp.PSI.values == psi)
        ax.plot(sp.GPA[k], sp.TUCE[k], mk, ms=2.8, color=c, mec='none', label=f'{lab}, PSI = {psi}')
ax.plot(T2.GPA, T2.TUCE, 'o', ms=5.5, mfc='none', mec='black', mew=0.6)
off2 = {20: (-0.16, 0.9), 14: (0.02, 0.9)}
for _, r in T2.iterrows(): dx, dy = off2.get(int(r.student), (0.04, 0.5)); ax.text(r.GPA + dx, r.TUCE + dy, str(int(r.student)), fontsize=5.4)
ax.set_ylim(11, 33); sty(ax, 'GPA', 'TUCE'); ax.legend(fontsize=4.4, handlelength=0.8, loc='upper left', ncol=2, columnspacing=0.6)
fin(fig, 'pj2.png')
# ---- 9-3 stackloss, the data (no fit or residuals: part (a) asks for them)
st = sm.datasets.stackloss.load_pandas().data; T3 = pd.read_csv(D('p9_3_runs.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
ax.plot(st.AIRFLOW, st.STACKLOSS, 'o', ms=2.6, color=GREY, mec='none', label='all 21 runs')
ax.plot(T3.airflow, T3.stackloss, 'o', ms=2.8, color=RED, mec='none', label='runs of the table')
for _, r in T3.iterrows(): ax.text(r.airflow + 0.6, r.stackloss + 0.6, str(int(r.run)), fontsize=5.6)
sty(ax, 'air flow', 'stack loss'); ax.legend(fontsize=5, handlelength=1, loc='upper left')
fin(fig, 'pj3.png')
print('ok')
