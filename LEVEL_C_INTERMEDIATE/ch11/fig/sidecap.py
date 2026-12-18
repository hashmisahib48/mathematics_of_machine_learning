"""Sidebar figures: the picture with its caption under it, as one image 1.75 in wide."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['mathtext.fontset'] = 'stix'
W = 1.75; DPI = 300
def cap(src, label, text, out):
    im = Image.open(os.path.join(HERE, 'png', src)).convert('RGB'); w, h = im.size; ih = W * h / w
    probe = plt.figure(figsize=(W, 1), dpi=DPI); r = probe.canvas.get_renderer()
    words = text.split(); lines, cur = [], ''
    first = label + '  '
    def width(s): t = probe.text(0, 0, s, fontsize=8, family='Liberation Serif'); x = t.get_window_extent(renderer=r).width / DPI; t.remove(); return x
    lw = width(first)
    for wd in words:
        trial = (cur + ' ' + wd).strip()
        if width(trial) + (lw if not lines else 0) <= W - 0.02 or not cur: cur = trial
        else: lines.append(cur); cur = wd
    lines.append(cur); plt.close(probe)
    lh = 8 / 72 * 1.2; ch = 0.06 + lh * len(lines)
    fig = plt.figure(figsize=(W, ih + ch), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(ih + ch, 0); ax.axis('off')
    ax.imshow(im, extent=(0, W, ih, 0), aspect='auto')
    y = ih + 0.06 + lh * 0.8
    ax.text(0, y, label, fontsize=8, family='Liberation Serif', weight='bold', color='#1F5FBF', va='baseline')
    for k, ln in enumerate(lines):
        ax.text(lw if k == 0 else 0, y + k * lh, ln, fontsize=8, family='Liberation Serif', color='#222222', va='baseline')
    fig.savefig(os.path.join(HERE, 'png', out), dpi=DPI, facecolor='white'); plt.close(fig)
cap('f1111.png', 'Figure 11.1-1', r'Twenty noisy points of $\sin x$, one fully grown tree, six of the bootstrap trees (thin) and the average of 100 bagged trees.', 'f1111s.png')
cap('f1121.png', 'Figure 11.2-1', r'Variance of an average of $B$ trees relative to one tree, Eq. 11.2-3; dotted, the floor $\rho$.', 'f1121s.png')
cap('f1171.png', 'Figure 11.7-1', r'Out-of-bag error of three ensembles on the breast cancer data against the number of trees.', 'f1171s.png')
cap('f1172.png', 'Figure 11.7-2', r'Diabetes features and two noise columns (red): MDI and permutation importance scaled to sum 1, means over five folds.', 'f1172s.png')
cap('pj1.png', 'Figure P11-1', r'The 178 wines on flavanoids and proline by class; the six wines of the table are ringed.', 'pj1s.png')
cap('pj2.png', 'Figure P11-2', r'Respondents by party identification, from strong Democrat (0) to strong Republican (6), and their expected vote.', 'pj2s.png')
cap('pj3.png', 'Figure P11-3', r'Food expenditure against income for the 235 households, with one fully grown regression tree.', 'pj3s.png')
