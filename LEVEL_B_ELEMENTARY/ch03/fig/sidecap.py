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
cap('f31.png', 'Figure 3.1-1', 'Lasso weights of the five deliveries against the penalty $\\alpha$. The temperature weight is zero from about $\\alpha=0.29$, the stops from about $\\alpha=1.15$; dotted lines mark $\\alpha=0.5$ and 2.', 'f31s.png')
cap('f32.png', 'Figure 3.2-1', 'The one-feature weight against $c$ for $s=1$. The lasso shifts the least-squares line toward zero by $\\alpha$ and is zero in the dead zone; a squared penalty only reduces the slope.', 'f32s.png')
cap('f33.png', 'Figure 3.2-2', 'Constrained form for two weights. The error ellipses, centered at the least-squares point (blue), first touch the lasso diamond at a corner, where $w_2=0$, but touch the ridge disc where both weights are non-zero.', 'f33s.png')
cap('f34.png', 'Figure 3.4-1', 'Coordinate descent of Example 3.4-3 on the contours of $J$. Each step moves parallel to one axis; the steps shrink by the factor 0.3567 toward the minimum (star).', 'f34s.png')
cap('f37.png', 'Figure 3.7-1', 'Diabetes data, standardized training features. Top: the ten lasso weights against $\\alpha$. Bottom: the five-fold cross-validation error; the dashed line marks the chosen $\\alpha=1.14$.', 'f37s.png')
cap('pj1.png', 'Figure P3-1', 'Copper data, 25 years. Top: world consumption against time. Bottom: the income index against time, two nearly collinear features.', 'pj1s.png')
cap('pj2.png', 'Figure P3-2', 'Scottish referendum, 32 districts. Yes vote against the standardized mortality rate (top) and against the female share of unemployment claims (bottom).', 'pj2s.png')
cap('pj3.png', 'Figure P3-3', 'State crime data, 2009. Murder rate against single-parent households (top), with DC marked, and against poverty (bottom).', 'pj3s.png')
