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
cap('f811.png', 'Figure 8.1-1', 'The six points, the maximum-margin line $x_1+x_2=3$ with the edges of its street (shaded) and the support vectors 3, 4 and 5 (ringed). The dotted line also separates the points, with a smaller margin.', 'f811s.png')
cap('f821.png', 'Figure 8.2-1', 'The 0\u20131 loss, the hinge loss of Eq. 8.2-6 and the squared hinge of LinearSVC as functions of the margin.'.replace('\\u2013', '\u2013'), 'f821s.png')
cap('f841.png', 'Figure 8.4-1', 'The eight points of Example 8.4-2 with $C=1$. The red segments show the slacks of points 3, 7 and 8; the free support vectors 4 and 5 are ringed.', 'f841s.png')
cap('f871.png', 'Figure 8.7-1', 'Breast tumors, 30 standardized features: support vectors of SVC(kernel="linear") and ten-fold cross-validated accuracy against $C$.', 'f871s.png')
cap('f872.png', 'Figure 8.7-2', 'Versicolor and virginica petals with the street of SVC(kernel="linear") for $C=0.01$ and $C=100$; support vectors ringed.', 'f872s.png')
cap('pj1.png', 'Figure P8-1', 'The 569 tumors on the two standardized features, the street of SVC with $C=1$ and the eight tumors of the table.', 'pj1s.png')
cap('pj2.png', 'Figure P8-2', 'Petal length and width of the 150 iris flowers; the five flowers of the table are ringed.', 'pj2s.png')
cap('pj3.png', 'Figure P8-3', 'Alcohol and proline of the wines of cultivars 0 and 1; the four wines of the table are ringed.', 'pj3s.png')
