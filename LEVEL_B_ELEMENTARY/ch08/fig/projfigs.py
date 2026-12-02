"""Sidebar figures of Problems 8-1 to 8-3 (real data)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import pandas as pd
from sklearn.datasets import load_digits
D = os.path.join(HERE, '..', 'data')
def fin(fig, name): fig.tight_layout(pad=0.25, h_pad=0.6); fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
X, y = load_digits(return_X_y=True)
# ---- P8-1: one image with pixels 27 and 36 marked; pixel totals N_c
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.9), dpi=300, gridspec_kw={'height_ratios': [1.15, 1]})
img = X[3].reshape(8, 8); a.imshow(img, cmap='Greys', vmin=0, vmax=16)
for k, c in [(27, RED), (36, BLUE)]:
    r, q = divmod(k, 8); a.add_patch(Rectangle((q - 0.5, r - 0.5), 1, 1, fill=False, ec=c, lw=1.4)); a.text(q, r, str(k), color=c, fontsize=5.5, ha='center', va='center', weight='bold', bbox=dict(fc='white', ec='none', pad=0.6))
for v in range(9): a.axhline(v - 0.5, color='#BBBBBB', lw=0.3); a.axvline(v - 0.5, color='#BBBBBB', lw=0.3)
a.set_xticks(range(8)); a.set_yticks(range(8)); a.tick_params(labelsize=5.5, length=0); a.set_title('image 3 of the data, digit %d' % y[3], fontsize=6.5, pad=2)
t = pd.read_csv(os.path.join(D, 'digits_counts.csv'))
b.bar(t.digit - 0.2, t.N_c_pix27, 0.4, color=RED, label='pixel 27'); b.bar(t.digit + 0.2, t.N_c_pix36, 0.4, color=BLUE, label='pixel 36')
b.set_xticks(range(10)); sty(b, 'digit $c$', r'$N_{cj}$'); b.legend(fontsize=5.8, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.16))
fin(fig, 'pj1.png')
# ---- P8-2: one image binarized at four thresholds; share of pixels on against t
fig = plt.figure(figsize=(2.05, 2.6), dpi=300)
for k, th in enumerate([0, 4, 8, 12]):
    ax = fig.add_axes([0.02 + k * 0.245, 0.62, 0.22, 0.3]); ax.imshow((X[3] > th).reshape(8, 8), cmap='Greys', vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title('$t=%d$' % th, fontsize=6.5, pad=2)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color('#999999'); sp.set_linewidth(0.5)
b = fig.add_axes([0.2, 0.12, 0.76, 0.38]); ts = np.arange(0, 16)
b.plot(ts, [(X > s).mean() for s in ts], 'o-', ms=2.2, color=OR, lw=1.1); sty(b, 'threshold $t$', 'share of pixels $x>t$'); b.set_ylim(0, 0.55)
fig.savefig(os.path.join(HERE, 'png', 'pj2.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- P8-3: share reporting an affair by rating of marriage and by religiousness
f = pd.read_csv(os.path.join(D, 'fair_tables.csv'))
fig, (a, b) = plt.subplots(2, 1, figsize=(2.05, 2.6), dpi=300)
for ax, feat, lab in [(a, 'rate_marriage', 'rating of marriage, 1 to 5'), (b, 'religious', 'religiousness, 1 to 4')]:
    q = f[f.feature == feat]; ax.bar(q.code, q.yes / (q.yes + q.no), color=PUR, width=0.6)
    for c, s, n in zip(q.code, q.yes / (q.yes + q.no), q.yes + q.no): ax.text(c, s + 0.02, str(n), ha='center', fontsize=5.5, color=GREY)
    ax.set_ylim(0, 0.9); ax.set_xticks(q.code); sty(ax, lab, 'share with affair')
fin(fig, 'pj3.png')
print('ok')
