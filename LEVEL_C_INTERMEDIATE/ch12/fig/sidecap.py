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
cap('f1211.png', 'Figure 12.1-1', r'Top: the three weighted stumps of the introductory example. Bottom: their sum $F_3$, positive exactly on the points with $y=+1$.', 'f1211s.png')
cap('f1221.png', 'Figure 12.2-1', r'The exponential loss lies above the 0–1 loss for every margin $yF$; the logistic loss is shown for comparison.', 'f1221s.png')
cap('f1222.png', 'Figure 12.2-2', r'The SAMME weight of Eq. 12.2-11 ($\nu=1$); it is positive while $\varepsilon<1-1/K$ (dots).', 'f1222s.png')
cap('f1271.png', 'Figure 12.7-1', r'AdaBoost with stumps on 426 tumors: training and test error and the bound of Eq. 12.2-8.', 'f1271s.png')
cap('f1272.png', 'Figure 12.7-2', r'Test accuracy on 450 digits for trees of depth 1, 2, 3 and 5 ($\nu=0.5$).', 'f1272s.png')
cap('pj1.png', 'Figure P12-1', r'Proline and flavanoids of the 178 wines, by cultivar.', 'pj1s.png')
cap('pj2.png', 'Figure P12-2', r'Share of wives with affairs by the rating of the marriage; counts above the bars.', 'pj2s.png')
cap('pj3.png', 'Figure P12-3', r'The 235 Engel households; circles mark the five of the table.', 'pj3s.png')
