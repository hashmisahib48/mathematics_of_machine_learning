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
cap('f81.png', 'Figure 8.1-1', 'Output of predict_proba of the four classifiers for the message “game vote vote rain”, trained on the six messages with $\\alpha=1$. The multinomial, complement and categorical models choose politics; the Bernoulli model chooses sport.', 'f81s.png')
cap('f82.png', 'Figure 8.2-1', 'Smoothing of the weather class of §8.1, which used rain twice and the other words never. As $\\alpha$ grows, the estimates of Eq. 8.2-5 move from $(0,0,1)$ toward the uniform $1/3$.', 'f82s.png')
cap('f872.png', 'Figure 8.7-2', 'Estimated probabilities of the seven party identifications, from strong Democrat (SD) to strong Republican (SR), among Clinton and Dole voters of the training set.', 'f872s.png')
cap('pj1.png', 'Figure P8-1', 'Top: one digit, 8 × 8 pixels with values 0 to 16; pixels are numbered row by row from 0. Bottom: total value $N_{cj}$ of pixels 27 and 36 in each class.', 'pj1s.png')
cap('pj2.png', 'Figure P8-2', 'Top: the digit of Figure P8-1 binarized at four thresholds $t$. Bottom: share of all pixel values of the data set that exceed $t$.', 'pj2s.png')
cap('pj3.png', 'Figure P8-3', 'Share of the 6366 women who reported any time in extramarital affairs, by rating of the marriage (top) and by religiousness (bottom); the numbers are the group sizes.', 'pj3s.png')
