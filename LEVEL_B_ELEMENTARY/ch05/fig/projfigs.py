"""Sidebar figures and data tables for the three case studies of Chapter 5 (real data)."""
import sys, os, csv, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib')); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from figstyle import *
from matplotlib.patches import Rectangle
from perceptron import Perceptron
from sklearn.datasets import load_wine, load_breast_cancer, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
warnings.simplefilter('ignore')
D = os.path.join(HERE, '..', 'data')
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7.5, labelpad=1); ax.set_ylabel(yl, fontsize=7.5, labelpad=1); ax.tick_params(labelsize=7, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', n), dpi=300, facecolor='white'); plt.close(fig)
# P5-1 wine cultivars 0 and 2, standardized alcohol and flavanoids, boundary of the class
W = load_wine(); m = np.isin(W.target, [0, 2]); X = W.data[m][:, [0, 6]]; y = W.target[m]
S = StandardScaler().fit_transform(X); o = Perceptron().fit(S, y); w, b = o.coef_[0], o.intercept_[0]
fig, ax = plt.subplots(figsize=(1.75, 1.3), dpi=300)
ax.plot(S[y == 0, 0], S[y == 0, 1], 'o', ms=2.4, mfc='white', mec=BLUE, mew=0.6, label='cultivar 0')
ax.plot(S[y == 2, 0], S[y == 2, 1], 's', ms=2.4, color=OR, mew=0, label='cultivar 2')
xs = np.linspace(-2.6, 2.4, 20); ax.plot(xs, -(w[0] * xs + b) / w[1], color=NAVY, lw=0.9)
ax.legend(fontsize=6, loc='upper left', handletextpad=0.1, borderaxespad=0.1); ax.set_ylim(-2.2, 3.2)
sty(ax, 'alcohol (standardized)', 'flavanoids (std.)'); fin(fig, 'pj1.png')
# P5-2 tumors: standardized worst radius and worst concave points
B = load_breast_cancer(); nm = list(B.feature_names); i, j = nm.index('worst radius'), nm.index('worst concave points')
S = StandardScaler().fit_transform(B.data); y = B.target
fig, ax = plt.subplots(figsize=(1.75, 1.3), dpi=300)
ax.plot(S[y == 1, i], S[y == 1, j], 'o', ms=1.8, mfc='none', mec=BLUE, mew=0.4, alpha=0.8, label='benign')
ax.plot(S[y == 0, i], S[y == 0, j], 's', ms=1.8, color=RED, mew=0, alpha=0.7, label='malignant')
ax.legend(fontsize=6, loc='lower right', handletextpad=0.1, borderaxespad=0.1)
sty(ax, 'worst radius (std.)', 'worst concave pts (std.)'); fin(fig, 'pj2.png')
# P5-3 the test digit of Table P5-3
Dg = load_digits(); Xtr, Xte, ytr, yte = train_test_split(Dg.data, Dg.target, test_size=0.25, random_state=0, stratify=Dg.target)
fig, ax = plt.subplots(figsize=(1.0, 1.0), dpi=300)
ax.imshow(Xte[5].reshape(8, 8), cmap='Greys', vmin=0, vmax=16); ax.set_xticks([]); ax.set_yticks([])
for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(GREY); s_.set_linewidth(0.5)
fig.subplots_adjust(0.03, 0.03, 0.97, 0.97); fig.savefig(os.path.join(HERE, 'png', 'pj3.png'), dpi=300, facecolor='white'); plt.close(fig)
# data tables for the hand calculations (pictures for the sidebar), values from data/*.csv
def tab(name, head, rows, cw, rh=0.175, hh=0.2, fs=7.0):
    Wd = 1.75; Hd = hh + rh * len(rows) + 0.02
    fig = plt.figure(figsize=(Wd, Hd), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis('off')
    xs = np.concatenate([[0], np.cumsum(cw)]) * Wd / sum(cw)
    for jj, h in enumerate(head):
        ax.add_patch(Rectangle((xs[jj], 0), xs[jj + 1] - xs[jj], hh, fc=NAVY, ec='white', lw=0.5))
        ax.text((xs[jj] + xs[jj + 1]) / 2, hh / 2, h, color='white', ha='center', va='center', fontsize=fs, weight='bold', family='Liberation Serif')
    for ii, rw in enumerate(rows):
        for jj, v in enumerate(rw):
            ax.add_patch(Rectangle((xs[jj], hh + ii * rh), xs[jj + 1] - xs[jj], rh, fc=LB if ii % 2 == 0 else 'white', ec='#B8C4D6', lw=0.4))
            ax.text((xs[jj] + xs[jj + 1]) / 2, hh + (ii + 0.5) * rh, v, ha='center', va='center', fontsize=fs, family='Liberation Serif', color='#222222')
    fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
neg = lambda v: v.replace('-', '−')
R = list(csv.reader(open(os.path.join(D, 'p5_1_wine_six.csv'))))[1:]
tab('pt1.png', ['Row', 'Cult.', 'Alc.', 'Flav.', '$z_1$', '$z_2$'], [[r[0], r[1], r[2], r[3], neg(r[4]), neg(r[5])] for r in R], [0.8, 0.75, 0.9, 0.8, 0.95, 0.95])
R = list(csv.reader(open(os.path.join(D, 'p5_2_tumors_six.csv'))))[1:]
tab('pt2.png', ['Row', 'Cl.', 'Radius', 'Conc.', '$z_1$', '$z_2$'], [[r[0], r[1], r[2], f'{float(r[3]):.4f}', neg(r[4]), neg(r[5])] for r in R], [0.75, 0.9, 0.95, 1.0, 0.9, 0.9])
R = list(csv.reader(open(os.path.join(D, 'p5_3_digit_scores.csv'))))[1:]
tab('pt3.png', ['Class', 'Score', 'Class', 'Score'], [[R[k][0], neg(str(int(float(R[k][1])))), R[k + 5][0], neg(str(int(float(R[k + 5][1]))))] for k in range(5)], [0.7, 1.1, 0.7, 1.1])
print('ok')
