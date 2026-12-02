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
cap('f61.png', 'Figure 6.1-1', 'The four observations of the introductory example. The hinge minimizer (blue) puts points 1, 2 and 3 exactly on its margin lines $f=\\pm1$; the log-loss line (green) is almost parallel to it.', 'f61s.png')
cap('f62.png', 'Figure 6.2-1', 'The five losses of $\\mathtt{SGDClassifier}$ as functions of the margin, with the zero-one loss. For $m\\geq-1$ the modified Huber loss equals the squared hinge; below $-1$ it continues as a straight line.', 'f62s.png')
cap('f63.png', 'Figure 6.2-2', 'Learning-rate schedules against the update counter $t$. The optimal schedule stays near $\\eta_1=\\alpha^{-1/4}$ for about $t_0=\\alpha^{-3/4}$ updates and then falls as $1/(\\alpha t)$.', 'f63s.png')
cap('f64.png', 'Figure 6.2-3', 'Top: steps from $\\mathbf{w}_t=(0.5,0.4)$ for observation 3, $\\mathbf{x}=(-1,1)$, $y=-1$. PA projects onto the half-plane $\\ell=0$, PA-I and PA-II ($C=0.3$) stop short. Bottom: step size against the loss for $\\|\\mathbf{x}_t\\|^2=1$, $C=0.5$.', 'f64s.png')
cap('f67.png', 'Figure 6.6-1', 'Test accuracy of the breast-cancer classifier of Listing 6.4 after each batch of 40 observations. The plain weights jump after an unlucky batch; the averaged weights change slowly.', 'f67s.png')
cap('pj1.png', 'Figure P6-1', 'Wine data. Top: proline against flavanoids for the three classes. Bottom: color intensity by class.', 'pj1s.png')
cap('pj2.png', 'Figure P6-2', 'Marriage survey data. Top: share of women reporting any time in affairs by the rating of the marriage, with group sizes. Bottom: the same share by years married.', 'pj2s.png')
cap('pj3.png', 'Figure P6-3', 'Election data, 1996. Top: party identification against political self-placement (jittered), by expected vote. Bottom: share expecting to vote for Dole by party identification.', 'pj3s.png')
