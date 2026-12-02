"""Figures 8.1-1, 8.2-1 (sidebar), 8.7-1 (main column) and 8.7-2 (sidebar)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
import statsmodels.api as sm
from sklearn.datasets import load_digits
import sklearn.naive_bayes as S
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
# ---- 8.1-1 posteriors of the four models for z = (1, 2, 1)
X = np.array([[0, 2, 0], [1, 1, 0], [2, 0, 0], [1, 0, 1], [2, 1, 0], [0, 0, 2]]); y = ['politics'] * 2 + ['sport'] * 3 + ['weather']; z = [[1, 2, 1]]
ms = [('Multinomial', S.MultinomialNB()), ('Bernoulli', S.BernoulliNB()), ('Complement', S.ComplementNB()), ('Categorical', S.CategoricalNB())]
fig, ax = plt.subplots(figsize=(2.05, 1.75), dpi=300)
cols = [BLUE, OR, GREEN]; w = 0.26
for k, (nm, m) in enumerate(ms):
    p = m.fit(X, y).predict_proba(z)[0]
    for c in range(3): ax.bar(k + (c - 1) * w, p[c], w, color=cols[c], label=['politics', 'sport', 'weather'][c] if k == 0 else None)
ax.set_xticks(range(4)); ax.set_xticklabels(['Multi-\nnomial', 'Bernoulli', 'Comple-\nment', 'Cate-\ngorical'], fontsize=6.2); ax.set_ylim(0, 0.75)
sty(ax, '', 'predict_proba'); ax.legend(fontsize=5.8, ncol=3, loc='upper center', handlelength=1, columnspacing=0.8, bbox_to_anchor=(0.5, 1.1))
fig.tight_layout(pad=0.2); fig.savefig(P('f81.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.2-1 smoothing of the weather class, theta_W against alpha
a = np.logspace(-2, 2, 200); NW = np.array([0, 0, 2.])
fig, ax = plt.subplots(figsize=(2.05, 1.6), dpi=300)
for j, (nm, c) in enumerate([('game, vote', BLUE), ('rain', RED)]):
    jj = 0 if j == 0 else 2; ax.plot(a, (NW[jj] + a) / (2 + 3 * a), color=c, lw=1.3, label=nm)
ax.axhline(1 / 3, color=GREY, lw=0.6, ls='--'); ax.text(0.012, 0.36, '$1/p=1/3$', fontsize=6, color=GREY)
ax.axvline(1, color=GREY, lw=0.5, ls=':'); ax.text(1.1, 0.9, 'Laplace', fontsize=6, color=GREY)
ax.set_xscale('log'); ax.set_ylim(0, 1.02); sty(ax, r'$\alpha$', r'$\hat\theta_{\mathrm{W}j}$'); ax.legend(fontsize=5.8, loc='center right')
fig.tight_layout(pad=0.2); fig.savefig(P('f82.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.7-1 digit templates: multinomial theta and Bernoulli theta (t = 7)
Xd, yd = load_digits(return_X_y=True)
m = S.MultinomialNB().fit(Xd, yd); b = S.BernoulliNB(binarize=7).fit(Xd, yd)
fig, axs = plt.subplots(2, 10, figsize=(4.4, 1.1), dpi=300)
for c in range(10):
    for r, (img, cm) in enumerate([(np.exp(m.feature_log_prob_[c]), 'Blues'), (np.exp(b.feature_log_prob_[c]), 'Oranges')]):
        ax = axs[r, c]; ax.imshow(img.reshape(8, 8), cmap=cm, vmin=0, vmax=img.max() if r == 0 else 1); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    axs[0, c].set_title(str(c), fontsize=7, pad=1.5)
axs[0, 0].set_ylabel('multinomial', fontsize=5.8); axs[1, 0].set_ylabel('Bernoulli', fontsize=5.8)
fig.tight_layout(pad=0.15, w_pad=0.1, h_pad=0.15); fig.savefig(P('f87.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 8.7-2 anes96: P(PID = k | class)
d = sm.datasets.anes96.load_pandas().data
Xa = d[['PID']].astype(int).values; ya = d.vote.astype(int).values
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.25, random_state=0, stratify=ya)
ma = S.CategoricalNB().fit(Xtr, ytr); th = np.exp(ma.feature_log_prob_[0])
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300); k = np.arange(7)
ax.bar(k - 0.2, th[0], 0.4, color=BLUE, label='Clinton'); ax.bar(k + 0.2, th[1], 0.4, color=RED, label='Dole')
ax.set_xticks(k); ax.set_xticklabels(['SD', 'WD', 'ID', 'I', 'IR', 'WR', 'SR'], fontsize=6)
sty(ax, 'party identification', r'$\hat\theta_{c,\mathrm{PID},k}$'); ax.legend(fontsize=6, loc='upper center')
fig.tight_layout(pad=0.2); fig.savefig(P('f872.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
