"""Sidebar figures: the picture with its caption under it, as one image 1.75 in wide."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['mathtext.fontset'] = 'stix'
W = 1.75; DPI = 300
def cap(src, label, text, out, iw=None):
    im = Image.open(os.path.join(HERE, 'png', src)).convert('RGB'); w, h = im.size
    iw = iw or W; ih = iw * h / w
    probe = plt.figure(figsize=(W, 1), dpi=DPI); r = probe.canvas.get_renderer()
    words = text.split(); lines, cur = [], ''
    def width(s): t = probe.text(0, 0, s, fontsize=8, family='Liberation Serif'); x = t.get_window_extent(renderer=r).width / DPI; t.remove(); return x
    lw = width(label + '  ')
    for wd in words:
        trial = (cur + ' ' + wd).strip()
        if width(trial) + (lw if not lines else 0) <= W - 0.02 or not cur: cur = trial
        else: lines.append(cur); cur = wd
    lines.append(cur); plt.close(probe)
    lh = 8 / 72 * 1.2; ch = 0.06 + lh * len(lines)
    fig = plt.figure(figsize=(W, ih + ch), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(ih + ch, 0); ax.axis('off')
    x0 = (W - iw) / 2; ax.imshow(im, extent=(x0, x0 + iw, ih, 0), aspect='auto')
    y = ih + 0.06 + lh * 0.8
    ax.text(0, y, label, fontsize=8, family='Liberation Serif', weight='bold', color='#1F5FBF', va='baseline')
    for k, ln in enumerate(lines):
        ax.text(lw if k == 0 else 0, y + k * lh, ln, fontsize=8, family='Liberation Serif', color='#222222', va='baseline')
    fig.savefig(os.path.join(HERE, 'png', out), dpi=DPI, facecolor='white'); plt.close(fig)
cap('f51.png', 'Figure 5.1-1', 'The six students of the introductory example (squares passed, circles failed) and the line $x_1+x_2=3$ that the perceptron learns.', 'f51s.png')
cap('f52.png', 'Figure 5.4-1', 'The third update of Example 5.4-1. Student 5 lies on the wrong side of the dashed line; adding $-\\tilde{\\mathbf{x}}_5$ turns the normal $\\mathbf{w}$ and shifts the line toward the point.', 'f52s.png')
cap('f53.png', 'Figure 5.2-1', 'The 0–1, perceptron and hinge losses of Chapter 2 as functions of the margin $yt$. The perceptron loss is zero for every correct point.', 'f53s.png')
cap('f54.png', 'Figure 5.2-2', 'Mistakes per epoch on two iris pairs (petal length and width). The separable pair needs three epochs; on the other pair the mistakes never stop.', 'f54s.png')
cap('f55.png', 'Figure 5.7-1', 'Mistakes per epoch of Listing 5.1 on the 426 standardized training tumors. The data are separable, but the margin is small and the first epoch free of mistakes is the 241st.', 'f55s.png')
cap('pj1.png', 'Figure P5-1', 'Wines of cultivars 0 and 2 with the line found by Listing 5.1 on the standardized features.', 'pj1s.png')
cap('pj2.png', 'Figure P5-2', 'The 569 tumors on two standardized features. The classes overlap.', 'pj2s.png')
cap('pj3.png', 'Figure P5-3', 'The sixth test digit (index 5) of the split of Problem 5-3, an 8 × 8 image with gray levels 0 to 16.', 'pj3s.png', iw=0.9)
cap('pt1.png', 'Table P5-1', 'Six wines in the order of training: row of load_wine, cultivar, alcohol, flavanoids, and the two standardized values.', 'pt1s.png')
cap('pt2.png', 'Table P5-2', 'Six tumors in the order of training: row, class (0 malignant, 1 benign), worst radius, worst concave points (rounded), and the standardized values.', 'pt2s.png')
cap('pt3.png', 'Table P5-3', 'The ten scores $t_c$ that the fitted Perceptron gives the digit of Figure P5-3.', 'pt3s.png')
print('ok')
