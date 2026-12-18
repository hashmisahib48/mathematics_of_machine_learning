"""Sidebar figures of Chapter 1 (width 1.75 in); every value computed here from the bundled data."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn import tree, ensemble as en
P = lambda n: os.path.join(HERE, 'png', n)
def fin(fig, n): fig.savefig(P(n), dpi=300, facecolor='white'); plt.close(fig)
def sty(ax, xl, yl): ax.set_xlabel(xl, fontsize=7.5); ax.set_ylabel(yl, fontsize=7.5); ax.tick_params(labelsize=7, length=2.2)
W = load_wine(); X, y = W.data, W.target
cols, mk = [BLUE, OR, RED], ['o', 's', '^']
S = StandardScaler().fit_transform(X)
# 1.1-1 the running example: principal component scores and the alcohol content
pca = PCA(2).fit(S); T = pca.transform(S); r = pca.explained_variance_ratio_
fig, (a, b) = plt.subplots(2, 1, figsize=(1.75, 2.9), dpi=300)
for k in range(3): a.plot(T[y == k, 0], T[y == k, 1], mk[k], ms=2.4, color=cols[k], alpha=0.85, mew=0, label=f'cultivar {k}')
a.legend(fontsize=6.2, frameon=False, loc='lower right', handletextpad=0.1, borderaxespad=0.05, ncol=1)
sty(a, f'component 1 ({100 * r[0]:.1f} %)', f'component 2 ({100 * r[1]:.1f} %)'); a.set_ylim(-6.6, 4.2)
b.hist([X[y == k, 0] for k in range(3)], bins=np.arange(11, 15.01, 0.25), stacked=True, color=cols, alpha=0.85)
sty(b, 'alcohol (% by volume)', 'wines')
fig.tight_layout(pad=0.3, h_pad=0.6); fin(fig, 'f11.png')
print('f11 shares', r.round(3))
# 1.3-1 the roles of an estimator in Level C
fig = plt.figure(figsize=(1.75, 2.3), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(13.1, 0); ax.axis('off')
def bx(x, yy, w, h, t, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle='round,pad=0,rounding_size=0.3', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, yy + (0.25 * h + 0.1 if t.count('\n') < 2 else 0.36 * h), t, ha='center', va='center', fontsize=5.9, color=NAVY, linespacing=1.05)
    ax.text(x + w / 2, yy + (0.72 if t.count('\n') < 2 else 0.83) * h, sub, ha='center', va='center', fontsize=5.0, color=GREY, style='italic', linespacing=1.0)
bx(1.8, 0.1, 6.4, 1.6, 'estimator: $\\mathtt{fit}$, $\\mathtt{set\\_params}$', 'every class of the book', LGREY, GREY)
R = [('transformer\n$\\mathtt{transform}$', 'PCA, TruncatedSVD', '#E7F4EC', GREEN),
     ('clusterer\n$\\mathtt{fit\\_predict}$', 'Agglomerative, DBSCAN', '#E0F2F1', TEAL),
     ('classifier\n$\\mathtt{decision\\_function}$', 'SVC, LinearSVC', LB, BLUE),
     ('probabilities\n$\\mathtt{predict\\_proba}$', 'GaussianMixture, forests', LB, BLUE),
     ('density\n$\\mathtt{score\\_samples}$', 'GaussianMixture, KDE', PINK, RED),
     ('ensemble\n$\\mathtt{staged\\_predict}$\n$\\mathtt{oob\\_score\\_}$', 'AdaBoost; forests', '#F1E8F7', PUR)]
for k, (t, sub, fc, ec) in enumerate(R):
    x = 0.1 if k % 2 == 0 else 5.1; yy = 2.45 + (k // 2) * 2.78
    bx(x, yy, 4.8, 2.55, t, sub, fc, ec)
bx(1.2, 10.85, 7.6, 2.0, 'incremental: $\\mathtt{partial\\_fit}$', 'IncrementalPCA, MiniBatchKMeans', '#FFF4E0', OR)
for xx in (2.5, 7.5): arr(ax, (5.0 + (xx - 5.0) * 0.35, 1.7), (xx, 2.42), c=GREY, lw=0.6, ms=4)
fin(fig, 'f13.png')
# 1.4-1 two previews: a curved boundary from an RBF kernel, and ensembles of trees
Z = X[:, [1, 10]]; sc = StandardScaler().fit(Z); Zs = sc.transform(Z)
svc = SVC().fit(Zs, y)
fig, (a, b) = plt.subplots(2, 1, figsize=(1.75, 3.0), dpi=300, gridspec_kw={'height_ratios': [1.35, 1]})
g0, g1 = np.meshgrid(np.linspace(0.5, 6.0, 300), np.linspace(0.4, 1.8, 300))
G = svc.predict(sc.transform(np.c_[g0.ravel(), g1.ravel()])).reshape(g0.shape)
from matplotlib.colors import ListedColormap
a.contourf(g0, g1, G, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(['#DCE8F8', '#FDEBD0', '#F6D5D1']))
a.contour(g0, g1, G, levels=[0.5, 1.5], colors=GREY, linewidths=0.5)
for k in range(3): a.plot(Z[y == k, 0], Z[y == k, 1], mk[k], ms=2.2, color=cols[k], alpha=0.9, mew=0)
sty(a, 'malic acid (g/L)', 'hue')
names = ['tree', 'bagging', 'forest', 'AdaBoost']
ms_ = [tree.DecisionTreeClassifier(random_state=0), en.BaggingClassifier(random_state=0), en.RandomForestClassifier(random_state=0), en.AdaBoostClassifier(random_state=0)]
acc = [cross_val_score(m, X, y).mean() for m in ms_]
b.barh(np.arange(4)[::-1], acc, color=[GREY, PUR, PUR, PUR], height=0.62)
for k, v in enumerate(acc): b.text(v - 0.008, 3 - k, f'{v:.3f}', ha='right', va='center', fontsize=6.2, color='white')
b.set_yticks(np.arange(4)[::-1]); b.set_yticklabels(names, fontsize=6.6); b.set_xlim(0.8, 1.0); sty(b, '5-fold CV accuracy', '')
fig.tight_layout(pad=0.3, h_pad=0.6); fin(fig, 'f14.png')
print('f14 svc train acc', round(svc.score(Zs, y), 3), 'cv', [round(v, 3) for v in acc])
