"""Sidebar figures of Chapter 2: the picture with its caption under it, as one image 1.75 in wide."""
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
cap('f211.png', 'Figure 2.1-1', r'The rows of $X$ of Example 2.1-1 and their projections (red) onto $\mathbf{v}_1$. All three land on $(1,1)$, the rows of $X_1$; the squared red lengths add up to $d_2^2=4$.', 'f211s.png')
cap('f221.png', 'Figure 2.2-1', r'No threshold on $x$ separates the inner points from the outer ones; after the map $\phi(x)=(x,\,x^2)$ a horizontal line does.', 'f221s.png')
cap('f231.png', 'Figure 2.3-1', r'Jensen’s inequality for the concave logarithm: the chord lies below the curve. For $\mathbf{b}=(1,3)$ and $\mathbf{q}=(\frac{1}{2},\frac{1}{2})$ the gap at the midpoint is the KL divergence 0.1438.', 'f231s.png')
cap('f241.png', 'Figure 2.4-1', r'Example 2.4-1. Top: contours of $f$, the feasible half-plane and the optimum, where $\nabla f$ is a multiple of $\nabla c$. Bottom: the dual function, whose maximum equals the primal minimum.', 'f241s.png')
cap('f251.png', 'Figure 2.5-1', r'Variance of an average of $B$ equally correlated values, Eq. 2.5-3, with its floor $\rho\sigma^2$ (dotted). The red point is the simulation of Listing 2.3.', 'f251s.png')
cap('f261.png', 'Figure 2.6-1', r'The constant start $F_0$ of Example 2.6-1 and the fits after one and two stagewise rounds with stumps.', 'f261s.png')
print('ok')
