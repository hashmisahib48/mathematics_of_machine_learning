"""Sidebar figures of the three case studies of Chapter 3 (real data from statsmodels)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
# ---- copper
d = pd.read_csv(os.path.join(D, 'copper.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.6), dpi=300)
a.plot(d.TIME, d.WORLDCONSUMPTION / 1000, 'o-', ms=2.6, lw=0.7, color=BLUE); sty(a, 'time (year 1 to 25)', 'consumption (Mt)')
b.plot(d.INCOMEINDEX, d.TIME, 'o', ms=2.6, color=PUR); sty(b, 'income index', 'time')
fin(fig, 'pj1.png')
# ---- Scotland
d = pd.read_csv(os.path.join(D, 'scotland.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.6), dpi=300)
a.plot(d.MOR, d.YES, 'o', ms=2.6, color=BLUE); sty(a, 'standardized mortality (UK = 100)', 'yes vote (%)')
b.plot(d.UNEMPF, d.YES, 'o', ms=2.6, color=RED); sty(b, 'female share of claims (%)', 'yes vote (%)')
fin(fig, 'pj2.png')
# ---- state crime
d = pd.read_csv(os.path.join(D, 'statecrime.csv'), index_col=0)
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.6), dpi=300)
a.plot(d.single, d.murder, 'o', ms=2.6, color=BLUE); sty(a, 'single-parent households (%)', 'murders per 100 000')
a.annotate('DC', (d.single.iloc[8], d.murder.iloc[8]), xytext=(-12, -2), textcoords='offset points', fontsize=6.3, color=RED)
b.plot(d.poverty, d.murder, 'o', ms=2.6, color=GREEN); sty(b, 'below poverty line (%)', 'murders per 100 000')
fin(fig, 'pj3.png')
print('ok')
