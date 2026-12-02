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
cap('f101.png', 'Figure 10.1-1', 'Six training points of three classes (numbered), their centroids (large open markers) and the nearest-centroid regions. The circles of radius 1 (dotted) and 2 (dashed) are centered at the new point $\\mathbf{z}=(3,\\,3)$.', 'f101s.png')
cap('f102.png', 'Figure 10.2-1', 'Shrunken centroids of the six points as the threshold $\\Delta$ grows. Feature $x_2$ (dashed) is removed at $\\Delta=0.467$; at $\\Delta=2.939$ all centroids meet at the overall mean.', 'f102s.png')
cap('f107.png', 'Figure 10.7-1', 'Shrunken deviations of the 13 standardized wine features against the threshold, one panel per cultivar. Every path falls linearly to zero; the three that survive longest are colored.', 'f107s.png')
cap('f1072.png', 'Figure 10.7-2', 'Centroids of the ten digits as 8 × 8 images: class means (top) and class medians (bottom), the centroids of the Euclidean and the Manhattan rule.', 'f1072s.png')
cap('pj1.png', 'Figure P10-1', 'Standardized deviations of the malignant centroid for the 30 features. The dotted lines mark the thresholds 4 and 10.', 'pj1s.png')
cap('pj2.png', 'Figure P10-2', 'Engel data, food expenditure against income, with radius-neighbors regressions for $r=100$ and $r=400$. Gaps in the curves are empty neighborhoods.', 'pj2s.png')
cap('pj3.png', 'Figure P10-3', 'Iris petals with the class medians (open markers), the flower of part (b) (star) with a circle of radius 0.3, and the unusual flower of part (d) (cross).', 'pj3s.png')
