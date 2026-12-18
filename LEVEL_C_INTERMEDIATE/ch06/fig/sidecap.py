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
cap('f611.png', 'Figure 6.1-1', 'The six values (dots, colored by their larger responsibility), the fitted mixture density $p(x)$ and its two weighted components. A new value 3 (diamond) belongs to both components.', 'f611s.png')
cap('f621.png', 'Figure 6.2-1', 'The log-likelihood of the six values and Jensen’s lower bound as functions of $\\mu_2$, all other parameters at the start $\\theta^{(0)}$. The bound touches at $\\mu_2=8$; its maximum, 7.764, raises the log-likelihood.', 'f621s.png')
cap('f641.png', 'Figure 6.4-1', 'Log-likelihood of the six values after each EM iteration from $\\theta^{(0)}$ (lower_bounds_ of scikit-learn times $n$). It never decreases.', 'f641s.png')
cap('f671.png', 'Figure 6.7-1', 'BIC of the iris mixtures (four features) for $K=1,\\ldots,6$ and the four covariance types; full covariances with $K=2$ give the smallest value.', 'f671s.png')
cap('pj1.png', 'Figure P6-1', 'Annual flow of the Nile at Aswan, 1871–1970, with the year 1898 marked.', 'pj1s.png')
cap('pj2.png', 'Figure P6-2', 'Worst radius and 100 × worst concave points of the 569 tumors, colored by diagnosis.', 'pj2s.png')
cap('pj3.png', 'Figure P6-3', 'The 542 images of the digits 0, 3 and 4 on their first two principal components, colored by digit.', 'pj3s.png')
