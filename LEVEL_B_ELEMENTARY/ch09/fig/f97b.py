"""Figure 9.7-2: breast cancer, mean test accuracy against training size (50 stratified splits)."""
import sys, os, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
warnings.simplefilter('ignore')
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L
from sklearn.model_selection import train_test_split
X, y = load_breast_cancer(return_X_y=True)
N = [20, 30, 40, 50, 60, 80, 100, 150, 200, 300]; A = {0: [], 1: []}
for n in N:
    a = {0: [], 1: []}
    for rep in range(50):
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=n, stratify=y, random_state=rep)
        a[0].append(L().fit(Xtr, ytr).score(Xte, yte)); a[1].append(L(solver='lsqr', shrinkage='auto').fit(Xtr, ytr).score(Xte, yte))
    for k in a: A[k].append(np.mean(a[k]))
    print(n, round(A[0][-1], 3), round(A[1][-1], 3))
fig, ax = plt.subplots(figsize=(2.75, 1.4), dpi=300)
ax.plot(N, A[0], 'o-', color=RED, ms=2.8, lw=1, label='LDA, svd')
ax.plot(N, A[1], 's-', color=BLUE, ms=2.8, lw=1, label='LDA, shrinkage="auto"')
ax.axvline(30, color=GREY, lw=0.5, ls=':'); ax.text(31, 0.80, '$n=p$', fontsize=6.5, color=GREY)
ax.set_xscale('log'); ax.set_xticks([20, 30, 50, 100, 200, 300]); ax.set_xticklabels(['20', '30', '50', '100', '200', '300']); ax.minorticks_off()
ax.set_xlabel('training biopsies $n$', fontsize=7); ax.set_ylabel('mean test accuracy', fontsize=7); ax.tick_params(labelsize=6.3, length=2.2)
ax.legend(fontsize=6, loc='lower right', handlelength=1.4)
fig.tight_layout(pad=0.2); fig.savefig(os.path.join(HERE, 'png', 'f97b.png'), dpi=300, facecolor='white'); plt.close(fig)
# sidebar version, 1.75 in wide
fig, ax = plt.subplots(figsize=(1.75, 1.45), dpi=300)
ax.plot(N, A[0], 'o-', color=RED, ms=2.2, lw=0.9, label='LDA, svd')
ax.plot(N, A[1], 's-', color=BLUE, ms=2.2, lw=0.9, label='shrinkage="auto"')
ax.axvline(30, color=GREY, lw=0.5, ls=':'); ax.text(31, 0.78, '$n=p$', fontsize=5.5, color=GREY)
ax.set_xscale('log'); ax.set_xticks([20, 30, 50, 100, 300]); ax.set_xticklabels(['20', '30', '50', '100', '300']); ax.minorticks_off()
ax.set_xlabel('training biopsies $n$', fontsize=6); ax.set_ylabel('mean test accuracy', fontsize=6); ax.tick_params(labelsize=5.5, length=2)
ax.legend(fontsize=5.2, loc='lower right', handlelength=1.2)
fig.tight_layout(pad=0.2); fig.savefig(os.path.join(HERE, 'png', 'f97b_side.png'), dpi=300, facecolor='white'); plt.close(fig)
