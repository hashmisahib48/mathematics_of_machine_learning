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
cap('f511.png', 'Figure 5.1-1', 'Bisecting k-means on the seven points with $K=3$. The dashed line is the first split; the dotted line is the second, which bisects the cluster of larger SSE (top) or of more points (bottom).', 'f511s.png')
cap('f521.png', 'Figure 5.2-1', 'Mean batch inertia and its smoothed value $s_t$ (Eq. 5.2-10) for the digits, $b=100$, seed 0. The best $s_t$ comes at step 34; ten steps without a new minimum stop the run at step 44.', 'f521s.png')
cap('f571.png', 'Figure 5.7-1', 'Inertia of the digits clustering against the number of point-center distances computed, ten seeds per method, counted with the own classes.', 'f571s.png')
cap('f572.png', 'Figure 5.7-2', 'Inflation of the 202 quarters of macrodata, colored by the four clusters of bisecting k-means (biggest_inertia); the legend gives the cluster means that set them apart.', 'f572s.png')
cap('pj1.png', 'Figure P5-1', 'Standardized radius and concave points of the 569 tumors, the two centers of the table and the four tumors of the batch.', 'pj1s.png')
cap('pj2.png', 'Figure P5-2', 'Standardized poverty and violent crime rate of the 51 rows, colored by the two clusters of the table; crosses mark the cluster means.', 'pj2s.png')
cap('pj3.png', 'Figure P5-3', 'Body mass index and s5 of the 442 patients; the six patients of the table are labeled.', 'pj3s.png')
