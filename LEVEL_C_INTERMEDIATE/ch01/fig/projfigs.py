"""Sidebar figures of the three problems of Chapter 1 (real data, values from the data files and the estimators)."""
import sys, os, csv
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from sklearn.datasets import load_wine, load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7.5); ax.set_ylabel(yl, fontsize=7.5); ax.tick_params(labelsize=7, length=2.2)
def fin(fig, n): fig.tight_layout(pad=0.25); fig.savefig(os.path.join(HERE, 'png', n), dpi=300, facecolor='white'); plt.close(fig)
cols, mk = [BLUE, OR, RED], ['o', 's', '^']
# P1-1 standardized phenols and flavanoids, with the two diagonal directions
W = load_wine(); X, y = W.data, W.target; nm = list(W.feature_names)
Z = StandardScaler().fit_transform(X[:, [nm.index('total_phenols'), nm.index('flavanoids')]])
fig, ax = plt.subplots(figsize=(1.75, 1.6), dpi=300)
for k in range(3): ax.plot(Z[y == k, 0], Z[y == k, 1], mk[k], ms=2.2, color=cols[k], alpha=0.75, mew=0, label=f'cultivar {k}')
for v, lab in [((1, 1), '$\\mathbf{v}_1$'), ((1, -1), '$\\mathbf{v}_2$')]:
    v = np.array(v) / np.sqrt(2); arr(ax, (0, 0), tuple(2.2 * v), c=NAVY, lw=1.0, ms=6); ax.text(*((2.2 * v) + np.array([0.45, 0.25 if v[1] > 0 else -0.25])), lab, fontsize=7.5, color=NAVY, ha='center', va='center')
ax.legend(fontsize=5.8, frameon=False, loc='upper left', handletextpad=0.1, borderaxespad=0.05)
ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.6); ax.set_aspect('equal'); sty(ax, 'phenols (std.)', 'flavanoids (std.)'); fin(fig, 'pj1.png')
# P1-2 tumors on two standardized features with the three lines of the table
B = load_breast_cancer(); bn = list(B.feature_names)
Zb = StandardScaler().fit_transform(B.data[:, [bn.index('mean concave points'), bn.index('mean texture')]]); t = B.target
L = list(csv.reader(open(os.path.join(HERE, '..', 'data', 'p1_2_lines.csv'))))[1:]
fig, ax = plt.subplots(figsize=(1.75, 1.75), dpi=300)
ax.plot(Zb[t == 1, 0], Zb[t == 1, 1], 'o', ms=1.6, color=BLUE, alpha=0.5, mew=0, label='benign')
ax.plot(Zb[t == 0, 0], Zb[t == 0, 1], '^', ms=1.8, color=RED, alpha=0.5, mew=0, label='malignant')
u = np.linspace(-2, 4.5, 10)
for (name, w1, w2, b), c, ls in zip(L, [GREY, GREEN, NAVY], ['--', '-.', '-']):
    w1, w2, b = float(w1), float(w2), float(b); ax.plot(u, -(w1 * u + b) / w2, color=c, lw=0.9, ls=ls, label={'Perceptron': 'perceptron', 'LogisticRegression': 'logistic', 'SVC': 'linear SVM'}[name])
for k in [0, 19, 76, 215, 414, 455]: ax.plot(*Zb[k], 'D', ms=3.2, mfc='white', mec=NAVY, mew=0.7)
ax.set_xlim(-1.4, 4.2); ax.set_ylim(-2.6, 4.2); ax.legend(fontsize=5.4, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.27), ncol=3, handletextpad=0.2, columnspacing=0.6, handlelength=1.4)
sty(ax, 'concave points (std.)', 'texture (std.)'); fin(fig, 'pj2.png')
# P1-3 the five bagged trees on the 111 test patients: tree predictions against the bagged one
D = load_diabetes(); X_tr, X_te, y_tr, y_te = train_test_split(D.data, D.target, test_size=0.25, random_state=0)
bag = BaggingRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=5, random_state=0).fit(X_tr, y_tr)
fig, ax = plt.subplots(figsize=(1.75, 1.35), dpi=300)
o = np.argsort(bag.predict(X_te))
for e, f in zip(bag.estimators_, bag.estimators_features_): ax.plot(np.arange(111), e.predict(X_te[:, f])[o], '_', ms=2.5, color=GREY, alpha=0.6, mew=0.6)
ax.plot(np.arange(111), y_te[o], 'o', ms=1.6, color=OR, mew=0, alpha=0.8, label='target')
ax.plot(np.arange(111), bag.predict(X_te)[o], '-', color=PUR, lw=1.1, label='bagged')
ax.legend(fontsize=5.6, frameon=False, loc='upper left', handletextpad=0.2, borderaxespad=0.05)
sty(ax, 'test patients, sorted', 'progression'); fin(fig, 'pj3.png')
# data tables for the sidebar, values from the data files
from matplotlib.patches import Rectangle
def tab(name, head, rows, cw, rh=0.17, hh=0.19, fs=6.8):
    Wd = 1.75; Hd = hh + rh * len(rows) + 0.02
    fig = plt.figure(figsize=(Wd, Hd), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis('off')
    xs = np.concatenate([[0], np.cumsum(cw)]) * Wd / sum(cw)
    for j, h in enumerate(head):
        ax.add_patch(Rectangle((xs[j], 0), xs[j + 1] - xs[j], hh, fc=NAVY, ec='white', lw=0.5))
        ax.text((xs[j] + xs[j + 1]) / 2, hh / 2, h, color='white', ha='center', va='center', fontsize=fs, weight='bold', family='Liberation Serif')
    for i, rw in enumerate(rows):
        for j, v in enumerate(rw):
            ax.add_patch(Rectangle((xs[j], hh + i * rh), xs[j + 1] - xs[j], rh, fc=LB if i % 2 == 0 else 'white', ec='#B8C4D6', lw=0.4))
            ax.text((xs[j] + xs[j + 1]) / 2, hh + (i + 0.5) * rh, v, ha='center', va='center', fontsize=fs, family='Liberation Serif', color='#222222')
    fig.savefig(os.path.join(HERE, 'png', name), dpi=300, facecolor='white'); plt.close(fig)
rd = lambda f: list(csv.reader(open(os.path.join(HERE, '..', 'data', f))))[1:]
m = lambda v: v.replace('-', '\u2212')
R = rd('p1_1_wine_phenols.csv')
tab('pt1.png', ['Wine', 'Cultivar', 'Phenols', 'Flavanoids'], [[x[0], x[1], f'{float(x[2]):.2f}', f'{float(x[3]):.2f}'] for x in R], [0.8, 0.9, 1.0, 1.1])
R = rd('p1_2_tumor_lines.csv')
tab('pt2.png', ['Row', 'Concave', 'Texture', '$y$'], [[x[0], m(f'{float(x[1]):.2f}'), m(f'{float(x[2]):.2f}'), m(('+' if int(x[3]) > 0 else '') + x[3])] for x in R], [0.8, 1.0, 1.0, 0.6])
R = rd('p1_3_diabetes_trees.csv')
tab('pt3.png', ['', 'Pat. 0', 'Pat. 1', 'Pat. 2', 'Pat. 3'], [['$y$'] + [x[1] for x in R]] + [[f'Tree {b}'] + [x[1 + b] for x in R] for b in range(1, 6)], [0.95, 0.8, 0.8, 0.8, 0.8])
print('ok')
