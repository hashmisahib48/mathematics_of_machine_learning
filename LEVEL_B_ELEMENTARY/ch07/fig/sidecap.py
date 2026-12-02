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
cap('f71.png', 'Figure 7.1-1', 'Probabilities of the three species against petal length for the model fitted to the six flowers (dots). The dotted lines are the class boundaries at 3.17 and 4.90 cm.', 'f71s.png')
cap('f72.png', 'Figure 7.2-1', 'Softmax regression on the petals of all 150 iris flowers ($C=1$). The regions are separated by straight lines; inside the dashed curves the largest probability exceeds 0.9.', 'f72s.png')
cap('pj1.png', 'Figure P7-1', 'ANES 1996. Top: party identification (blue Democrat to red Republican) for each liberal-conservative self-placement. Bottom: probabilities of the model with selfLR alone.', 'pj1s.png')
cap('pj2.png', 'Figure P7-2', 'Mode choice of 210 travelers. Top: household income by chosen mode. Bottom: generalized costs of air and car travel, colored by the chosen mode.', 'pj2s.png')
cap('pj3.png', 'Figure P7-3', 'Ratings of the marriage by 6366 women. Top: number of women per rating. Bottom: mean affairs measure (red) and mean years married (blue) per rating.', 'pj3s.png')
