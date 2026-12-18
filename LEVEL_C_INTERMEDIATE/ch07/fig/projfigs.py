"""Sidebar figures of Problems 7-1 to 7-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
import statsmodels.api as sm
from sklearn import cluster
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
DATA = os.path.join(HERE, '..', 'data')
# ---- 7-1
bc = load_breast_cancer(); df = pd.DataFrame(bc.data, columns=bc.feature_names)
F = StandardScaler().fit_transform(df[['mean radius', 'mean concave points']])
T = pd.read_csv(os.path.join(DATA, 'p7_1_tumors.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
for t, c, lb in [(0, RED, 'malignant'), (1, BLUE, 'benign')]:
    s = bc.target == t; ax.plot(F[s, 0], F[s, 1], 'o', ms=1.5, color=c, alpha=0.45, mec='none', label=lb)
ax.plot(T.radius, T.concave, 's', ms=3.4, mfc='none', mec='black', mew=0.7, label='table')
sty(ax, 'mean radius (std.)', 'mean concave points (std.)'); ax.legend(fontsize=5.4, handlelength=1, loc='upper left')
fin(fig, 'pj1.png')
# ---- 7-2
sc = sm.datasets.statecrime.load_pandas().data
Z = StandardScaler().fit_transform(sc[['murder', 'poverty']])
T2 = pd.read_csv(os.path.join(DATA, 'p7_2_states.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.plot(Z[:, 0], Z[:, 1], 'o', ms=2.0, color=GREY, alpha=0.6, mec='none')
for _, r in T2.iterrows():
    ax.plot(r.z_murder, r.z_poverty, 'o', ms=3.4, color=OR, mec=NAVY, mew=0.4)
    ax.text(r.z_murder + 0.15, r.z_poverty + (0.18 if r.state == 'Vermont' else -0.05), r.state, fontsize=5.4, color=NAVY, va='center')
sty(ax, 'murder rate (std.)', 'poverty rate (std.)'); ax.set_xlim(-1.5, 5.2)
fin(fig, 'pj2.png')
# ---- 7-3
e = sm.datasets.engel.load_pandas().data
T3 = pd.read_csv(os.path.join(DATA, 'p7_3_households.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
ax.loglog(e.income, e.foodexp, 'o', ms=1.6, color=BLUE, alpha=0.55, mec='none')
ax.plot(T3.income, T3.foodexp, 's', ms=3.2, mfc='none', mec=RED, mew=0.7)
for _, r in T3.head(3).iterrows(): ax.text(r.income * 0.93, r.foodexp * 1.07, str(int(r.household)), fontsize=5.6, color=RED, ha='right')
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ax.xaxis.set_major_locator(FixedLocator([500, 1000, 2000, 4000])); ax.xaxis.set_major_formatter(FixedFormatter(['500', '1000', '2000', '4000']))
ax.yaxis.set_major_locator(FixedLocator([300, 500, 1000, 2000])); ax.yaxis.set_major_formatter(FixedFormatter(['300', '500', '1000', '2000']))
ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
sty(ax, 'income (Belgian francs)', 'food expenditure (francs)')
fin(fig, 'pj3.png')
print('ok')
