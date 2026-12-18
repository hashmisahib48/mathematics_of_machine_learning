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
cap('f711.png', 'Figure 7.1-1', 'The twelve points. Top: DBSCAN core points (filled), the border point 6 (open), noise (cross) and the neighborhoods of points 5 and 7. Bottom: affinity propagation with the default preference and seed 0; each point points to its exemplar.', 'f711s.png')
cap('f721.png', 'Figure 7.2-1', 'The k-distance plot of the twelve points for $m=4$: the distance to the fourth nearest point, the point itself counted, in decreasing order.', 'f721s.png')
cap('f722.png', 'Figure 7.2-2', 'The two messages of affinity propagation, sent for every pair of points.', 'f722s.png')
cap('f741.png', 'Figure 7.4-1', 'The evidence $r(k,k)+a(k,k)$ of the six values over 18 iterations (Example 7.4-3). Points 2 and 5 become exemplars.', 'f741s.png')
cap('f771.png', 'Figure 7.7-1', 'Treasury bill rate of the 202 quarters of macrodata; crosses mark the quarters that DBSCAN ($\\varepsilon=1.8$, $m=8$) leaves as noise.', 'f771s.png')
cap('f772.png', 'Figure 7.7-2', 'The ten exemplars of the digits (preference $-50\\,000$, damping 0.9), in the order 0 to 9, with the sizes of their clusters.', 'f772s.png')
cap('pj1.png', 'Figure P7-1', 'Standardized radius and concave points of the 569 tumors; squares mark the six tumors of the table.', 'pj1s.png')
cap('pj2.png', 'Figure P7-2', 'Standardized murder and poverty rates of the 51 rows of statecrime and the five states of the table.', 'pj2s.png')
cap('pj3.png', 'Figure P7-3', 'Income and food expenditure of the 235 households (logarithmic axes); squares mark the six households of the table.', 'pj3s.png')
