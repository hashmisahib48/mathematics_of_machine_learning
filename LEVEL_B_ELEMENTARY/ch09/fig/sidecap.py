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
cap('f91.png', 'Figure 9.1-1', 'The eight flowers (circles versicolor, squares virginica) with their two-standard-deviation ellipses, the LDA boundary (solid) and the QDA boundary (dashed). The star is flower 71.', 'f91s.png')
cap('f92.png', 'Figure 9.2-1', 'LDA and QDA on the petals of all 150 iris flowers. LDA draws all classes with one ellipse shape and separates them by straight lines; QDA gives each class its own ellipse, and its boundaries are conics.', 'f92s.png')
cap('f93.png', 'Figure 9.2-2', 'Versicolor (blue) and virginica (red) petals projected on the direction of the mean difference and on Fisher\'s direction, Eq. 9.2-10. The Fisher ratio J rises from 2.06 to 2.57.', 'f93s.png')
cap('f97.png', 'Figure 9.7-1', 'The 178 wines in the two discriminant coordinates of Listing 9.5. Thirteen measurements are reduced to two numbers, and the cultivars separate almost completely.', 'f97s.png')
cap('pj1.png', 'Figure P9-1', 'The 32 students of the PSI study. Filled markers took part in PSI. The line is the LDA boundary fitted to GPA and TUCE with the sample priors.', 'pj1s.png')
cap('pj2.png', 'Figure P9-2', 'The 210 trips in the first two of the three discriminant coordinates of LDA fitted to the six features.', 'pj2s.png')
cap('pj3.png', 'Figure P9-3', 'Digits. Top: explained_variance_ratio_ of the nine discriminant directions. Bottom: for each of the 64 pixels, the number of digit classes in which it never changes.', 'pj3s.png')
cap('f97b_side.png', 'Figure 9.7-2', 'Mean test accuracy of LDA on the breast-cancer data without and with Ledoit–Wolf shrinkage against the number of training biopsies (logarithmic scale), 50 stratified splits each.', 'f97bs.png')
