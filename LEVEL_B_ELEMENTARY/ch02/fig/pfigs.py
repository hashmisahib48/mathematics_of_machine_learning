"""Sidebar figures for the four problems of Chapter 2 (real data, 1.75 in)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from PIL import Image
W = 1.75; DPI = 300; CL = [BLUE, OR, RED]
def sty(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8)
    ax.tick_params(labelsize=7.5, length=2.2)
def save(fig, name): fig.savefig(os.path.join(HERE, 'png', name), dpi=DPI, facecolor='white'); plt.close(fig)
def cap(src, label, text, out):
    im = Image.open(os.path.join(HERE, 'png', src)).convert('RGB'); w, h = im.size; ih = W * h / w
    probe = plt.figure(figsize=(W, 1), dpi=DPI); rr = probe.canvas.get_renderer()
    def width(s):
        t = probe.text(0, 0, s, fontsize=8, family='Liberation Serif')
        x = t.get_window_extent(renderer=rr).width / DPI; t.remove(); return x
    lw = width(label + '  '); lines, cur = [], ''
    for wd in text.split():
        trial = (cur + ' ' + wd).strip()
        if width(trial) + (lw if not lines else 0) <= W - 0.02 or not cur: cur = trial
        else: lines.append(cur); cur = wd
    lines.append(cur); plt.close(probe)
    lh = 8 / 72 * 1.2; ch = 0.06 + lh * len(lines)
    fig = plt.figure(figsize=(W, ih + ch), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(ih + ch, 0); ax.axis('off')
    ax.imshow(im, extent=(0, W, ih, 0), aspect='auto')
    y = ih + 0.06 + lh * 0.8
    ax.text(0, y, label, fontsize=8, family='Liberation Serif', weight='bold', color='#1F5FBF', va='baseline')
    for k, ln in enumerate(lines):
        ax.text(lw if k == 0 else 0, y + k * lh, ln, fontsize=8, family='Liberation Serif', color='#222222', va='baseline')
    fig.savefig(os.path.join(HERE, 'png', out), dpi=DPI, facecolor='white'); plt.close(fig)
from sklearn.datasets import load_diabetes, load_digits, load_wine, load_breast_cancer
from sklearn.feature_selection import f_classif
# P2-1 diabetes: |z_j| and two thresholds
D = load_diabetes(); y = D.target - D.target.mean(); Q, R = np.linalg.qr(D.data - D.data.mean(0)); z = Q.T @ y
fig, ax = plt.subplots(figsize=(W, 1.45), dpi=DPI)
ax.bar(np.arange(1, 11), np.abs(z), color=[RED if v < 0 else BLUE for v in z], width=0.7)
for lam, ls in [(50, '--'), (150, ':')]: ax.axhline(lam, color=NAVY, lw=0.8, ls=ls, label=rf'$\lambda={lam}$')
ax.legend(fontsize=6.3, loc='upper right', borderaxespad=0.1, handlelength=1.8)
ax.set_xticks(range(1, 11)); sty(ax, 'component $j$', r'$|z_j|$'); fig.tight_layout(pad=0.2); save(fig, 'pp1.png')
cap('pp1.png', 'Figure P2-1', 'Absolute values of the ten components $z_j$ for the diabetes data (blue positive, red negative) and two thresholds.', 'pp1s.png')
# P2-3 wine: standardized phenols and flavanoids
Wn = load_wine(); X = Wn.data[:, [5, 6]]; Z = (X - X.mean(0)) / X.std(0, ddof=1)
fig, ax = plt.subplots(figsize=(W, 1.75), dpi=DPI)
for k, (c_, m_) in enumerate(zip(CL, ['o', 's', '^'])): s_ = Wn.target == k; ax.plot(Z[s_, 0], Z[s_, 1], m_, ms=1.9, color=c_, alpha=0.8, label=f'class {k}')
for v, c_ in [((1, 1), NAVY), ((-1, 1), GREY)]: v = np.array(v) / np.sqrt(2); ax.annotate('', xy=tuple(1.8 * v), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=c_, lw=1.0))
ax.set_aspect('equal'); ax.legend(fontsize=5.8, loc='lower right', handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
sty(ax, 'total phenols (std.)', 'flavanoids (std.)'); fig.tight_layout(pad=0.2); save(fig, 'pp3.png')
cap('pp3.png', 'Figure P2-2', 'Standardized total phenols and flavanoids of 178 wines, with the directions $(1,1)/\\sqrt{2}$ and $(-1,1)/\\sqrt{2}$.', 'pp3s.png')
# P2-3 digits: total counts per pixel of the zeros and the ones
G = load_digits(); Xd, td = G.data, G.target
fig, axs = plt.subplots(1, 2, figsize=(W, 1.05), dpi=DPI)
for ax, k in zip(axs, (0, 1)):
    c = Xd[td == k].sum(0).reshape(8, 8)
    ax.imshow(c, cmap='Blues', vmin=0, vmax=c.max())
    for j in np.where(c.ravel() == 0)[0]: ax.text(j % 8, j // 8, '0', ha='center', va='center', fontsize=5.5, color=RED)
    for j in (24, 36): ax.add_patch(plt.Rectangle((j % 8 - 0.5, j // 8 - 0.5), 1, 1, fill=False, ec=OR, lw=1.0))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'digit {k}', fontsize=7.5, color=NAVY, pad=2)
fig.tight_layout(pad=0.2, w_pad=0.4); save(fig, 'pp5.png')
cap('pp5.png', 'Figure P2-3', 'Total count of each pixel over the images of 0 and of 1 (darker is larger). Red zeros mark pixels never inked; pixels 24 and 36 are framed.', 'pp5s.png')
