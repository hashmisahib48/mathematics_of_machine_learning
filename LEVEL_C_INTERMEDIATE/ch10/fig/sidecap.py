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
cap('f1011.png', 'Figure 10.1-1', r'Top: the five points, the kernel ridge curve (RBF, $\gamma=0.5$, $\lambda=0.1$), its weighted bumps and the ridge line. Bottom: the Gaussian density estimate of the five $x$ values with $h=1$.', 'f1011s.png')
cap('f1021.png', 'Figure 10.2-1', r'The six kernels of KernelDensity in one dimension, normalized to unit area.', 'f1021s.png')
cap('f1071.png', 'Figure 10.7-1', r'Ten-fold cross-validated $R^2$ of the RBF kernel ridge on the diabetes data over a grid of $\lambda$ and $\gamma$; best in bold.', 'f1071s.png')
cap('f1072.png', 'Figure 10.7-2', r'Gaussian density estimates of the 100 annual Nile flows with three bandwidths; the ticks are the flows.', 'f1072s.png')
cap('pj1.png', 'Figure P10-1', r'Yearly sunspot numbers, 1700 to 2008; the six years of the table are marked.', 'pj1s.png')
cap('pj2.png', 'Figure P10-2', r'Histogram of the 62 strike durations in bins of 10 days; the triangles mark the six strikes of the table.', 'pj2s.png')
cap('pj3.png', 'Figure P10-3', r'The 51 entries on standardized poverty and murder rate; the five of the table are labeled.', 'pj3s.png')
