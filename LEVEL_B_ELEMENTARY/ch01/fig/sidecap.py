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
cap('f11.png', 'Figure 1.1-1', 'The running example, 178 wines of three cultivars. Top: proline against flavanoids. Bottom: the alcohol content, stacked by cultivar.', 'f11s.png')
cap('f13.png', 'Figure 1.3-1', 'The roles of an estimator. Every estimator has fit; a transformer returns a new table, a predictor returns targets, and an incremental learner can also learn one batch at a time.', 'f13s.png')
cap('f14.png', 'Figure 1.4-1', 'Two previews on the standardized wine data. Top: the two discriminant coordinates of LDA (Chapter 9). Bottom: lasso weights for the alcohol content (Chapter 3); six of the twelve are exactly zero.', 'f14s.png')
cap('pj1.png', 'Figure P1-1', 'Wine data. Color intensity and proline by cultivar; the stars are the cultivar means, the diamond is wine 100.', 'pj1s.png')
cap('pj2.png', 'Figure P1-2', 'Blood serum measurements s1 and s2 of the 442 diabetes patients, as scaled in the data set.', 'pj2s.png')
cap('pj3.png', 'Figure P1-3', 'Mean radius of the 212 malignant breast masses in the two halves of the breast cancer data.', 'pj3s.png')
cap('pt1.png', 'Table P1-1', 'Cultivar means of color intensity and proline over all 178 wines, wine 100, and the standard deviations.', 'pt1s.png')
cap('pt2.png', 'Table P1-2', 'Least-squares weights of the ten standardized diabetes features.', 'pt2s.png')
cap('pt3.png', 'Table P1-3', 'Count, mean and variance of the mean radius of the malignant masses in the two halves of the data.', 'pt3s.png')
print('ok')
