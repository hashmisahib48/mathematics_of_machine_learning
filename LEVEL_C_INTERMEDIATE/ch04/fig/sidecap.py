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
cap('f411.png', 'Figure 4.1-1', 'The five points of the introductory example (top) and the dendrograms of single and complete linkage. The two clusters marked by the ellipses form first; the linkages differ in what follows.', 'f411s.png')
cap('f421.png', 'Figure 4.2-1', 'What each linkage measures between the sets $A$ (circles) and $B$ (squares): the closest pair, the farthest pair, the mean of the four dotted distances (average), or the centroids (crosses) weighted by the sizes (Ward).', 'f421s.png')
cap('f472.png', 'Figure 4.7-2', 'The top of the Ward dendrogram of the 178 standardized wines; numbers in parentheses count the wines below each leaf. The cut at $t=20$ gives three clusters.', 'f472s.png')
cap('pj1.png', 'Figure P4-1', 'Standardized murder rate against poverty for the 50 states and the District of Columbia (DC); the six states of the table and DC are marked.', 'pj1s.png')
cap('pj2.png', 'Figure P4-2', 'Inertia of the Ward cut with $K$ clusters, Eq. 4.2-6, and of k-means (10 starts) for the standardized wine data.', 'pj2s.png')
cap('pj3.png', 'Figure P4-3', 'Average-linkage dendrogram of the 30 breast cancer features with distance $1-|r|$; the dashed line marks $t=0.2$.', 'pj3s.png')
