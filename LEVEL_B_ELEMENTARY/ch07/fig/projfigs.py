"""Sidebar figures of Problems 7-1 to 7-3 (real data)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from sklearn.linear_model import LogisticRegression
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
cm = plt.get_cmap('RdBu_r')
# ---- anes96
a = pd.read_csv(os.path.join(D, 'anes96.csv')); y = a.PID.astype(int).values
fig, (p, q) = plt.subplots(2, 1, figsize=(2.05, 2.75), dpi=300)
tab = pd.crosstab(a.selfLR, a.PID, normalize='index')
bot = np.zeros(len(tab))
for k in range(7):
    p.bar(tab.index, tab[float(k)], bottom=bot, color=cm(0.08 + 0.84 * k / 6), width=0.8); bot += tab[float(k)].values
sty(p, 'self-placement selfLR', 'share of PID'); p.set_ylim(0, 1)
m = LogisticRegression(C=1.0).fit(a[['selfLR']].values, y); g = np.linspace(1, 7, 200)
Pg = m.predict_proba(g[:, None]); q.stackplot(g, Pg.T, colors=[cm(0.08 + 0.84 * k / 6) for k in range(7)])
q.set_xlim(1, 7); q.set_ylim(0, 1); sty(q, 'selfLR', 'model probability')
fin(fig, 'pj1.png')
# ---- modechoice
mc = pd.read_csv(os.path.join(D, 'modechoice.csv'))
fig, (p, q) = plt.subplots(2, 1, figsize=(2.05, 2.75), dpi=300)
names = ['air', 'train', 'bus', 'car']
p.boxplot([mc.hinc[mc['mode'] == k + 1] for k in range(4)], widths=0.55, medianprops=dict(color=RED), flierprops=dict(ms=2))
p.set_xticks(range(1, 5)); p.set_xticklabels(names); sty(p, 'chosen mode', 'household income')
for k, c in enumerate([BLUE, GREEN, OR, RED]):
    s = mc[mc['mode'] == k + 1]; q.plot(s.gc_air, s.gc_car, 'o', ms=2.0, color=c, alpha=0.8, label=names[k], mec='none')
q.plot([30, 300], [30, 300], color=GREY, lw=0.5, ls=':'); q.set_xlim(40, 280); q.set_ylim(20, 250)
sty(q, 'generalized cost, air', 'generalized cost, car'); q.legend(fontsize=5.6, ncol=2, handlelength=0.8, loc='upper left')
fin(fig, 'pj2.png')
# ---- fair
f = pd.read_csv(os.path.join(D, 'fair.csv'))
fig, (p, q) = plt.subplots(2, 1, figsize=(2.05, 2.75), dpi=300)
c = f.rate_marriage.value_counts().sort_index(); p.bar(c.index, c.values, color=BLUE, width=0.6)
sty(p, 'rating of the marriage', 'women')
yr = f.groupby('rate_marriage').yrs_married.mean(); af = f.groupby('rate_marriage').affairs.mean()
q.plot(yr.index, af.values, 'o-', color=RED, ms=3, lw=1); sty(q, 'rating of the marriage', 'mean affairs measure')
q2 = q.twinx(); q2.plot(yr.index, yr.values, 's--', color=BLUE, ms=2.5, lw=0.9); q2.tick_params(labelsize=6.3, length=2.2, colors=BLUE)
q2.set_ylabel('mean years married', fontsize=7, color=BLUE); q2.spines['right'].set_visible(True)
fin(fig, 'pj3.png')
print('ok')
