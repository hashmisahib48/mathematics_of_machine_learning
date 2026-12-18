"""Sidebar figures of Problems 5-1 to 5-3 (real data)."""
import sys, os, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from figstyle import *
import pandas as pd
import statsmodels.api as sm
from sklearn import cluster
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from kmtools import sqdist
def fin(fig, name): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 5-1
bc = load_breast_cancer(); cols = ['mean radius', 'mean texture', 'mean concave points']
F = StandardScaler().fit_transform(pd.DataFrame(bc.data, columns=bc.feature_names)[cols])
T = pd.read_csv(os.path.join(HERE, '..', 'data', 'p5_1_tumors.csv'))
fig, ax = plt.subplots(figsize=(2.05, 1.7), dpi=300)
for t, c, lb in [(0, RED, 'malignant'), (1, BLUE, 'benign')]:
    s = bc.target == t; ax.plot(F[s, 0], F[s, 2], 'o', ms=1.6, color=c, alpha=0.45, mec='none', label=lb)
ax.plot(T.radius[:2], T.concave[:2], 'X', ms=7, color=OR, mec='black', mew=0.5, label='centers')
ax.plot(T.radius[2:], T.concave[2:], 's', ms=3.6, mfc='none', mec='black', mew=0.7, label='batch')
sty(ax, 'mean radius (std.)', 'mean concave points (std.)'); ax.legend(fontsize=5.4, handlelength=1, loc='upper left')
fin(fig, 'pj1.png')
# ---- 5-2  (the data of the problem only: no part's answer)
sc = sm.datasets.statecrime.load_pandas().data
Z = StandardScaler().fit_transform(sc)
lab = cluster.BisectingKMeans(2, random_state=0).fit(Z).labels_
iv, ip = list(sc.columns).index('violent'), list(sc.columns).index('poverty')
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for k, c in [(0, BLUE), (1, RED)]:
    s = lab == k
    ax.plot(Z[s, ip], Z[s, iv], 'o', ms=2.2, color=c, alpha=0.75, mec='none', label=f'cluster {k + 1}')
    ax.plot(Z[s, ip].mean(), Z[s, iv].mean(), 'X', ms=6, color=c, mec='black', mew=0.5)
sty(ax, 'poverty (std.)', 'violent crime (std.)'); ax.legend(fontsize=5.4, handlelength=1, loc='upper left')
fin(fig, 'pj2.png')
# ---- 5-3  (the data of the problem only: no part's answer)
Dd = load_diabetes(scaled=False, as_frame=True).frame
six = pd.read_csv(os.path.join(HERE, '..', 'data', 'p5_3_patients.csv'), index_col=0)
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
ax.plot(Dd.bmi, Dd.s5, 'o', ms=1.5, color=GREY, alpha=0.5, mec='none')
ax.plot(six.bmi, six.s5, 'o', ms=3, color=BLUE, mec='black', mew=0.4)
for nm, r in six.iterrows():
    ax.annotate(nm, (r.bmi, r.s5), xytext=(2.5, 1.5), textcoords='offset points', fontsize=6, color=BLUE, weight='bold')
sty(ax, 'body mass index (kg/m$^2$)', 's5')
fin(fig, 'pj3.png')
print('ok')
