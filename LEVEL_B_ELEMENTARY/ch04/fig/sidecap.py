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
cap('f41.png', 'Figure 4.1-1', 'Points of equal penalty for two weights. The lasso diamond has corners on the axes, where one weight is zero; the ridge circle has none; the elastic net keeps the corners but bulges outward between them.', 'f41s.png')
cap('f42.png', 'Figure 4.2-1', 'The coordinate update of Eq. 4.2-6 as a function of $z_j$, for $v_j=1$, $\\lambda_1=1$ and $\\lambda_2=1$. The lasso sets small $z_j$ to zero; ridge only shrinks; the elastic net does both.', 'f42s.png')
cap('f43.png', 'Figure 4.2-2', 'Regularization paths of the two thermometers of §4.1. Read from right to left: at $\\alpha_{\\max}$ both weights are zero, and as $\\alpha$ decreases the paths approach least squares, $(2.37,\\,-0.63)$.', 'f43s.png')
cap('pj1.png', 'Figure P4-1', 'Grunfeld data. Top: investment against market value, one color per firm, logarithmic scales. Bottom: elastic-net path ($\\rho=0.5$) of value, capital and the eleven firm indicators.', 'pj1s.png')
cap('pj2.png', 'Figure P4-2', 'California test data. Top: share of students above the national median against the share of low-income students. Bottom: absolute correlations of the 20 standardized features; dark blocks are near-duplicates.', 'pj2s.png')
cap('pj3.png', 'Figure P4-3', 'State crime data, 2009. Violent crime and murder rates against the share of families with no spouse present; the District of Columbia (red) lies far from the states.', 'pj3s.png')
