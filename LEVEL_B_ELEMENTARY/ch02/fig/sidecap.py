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
cap('f211.png', 'Figure 2.1-1', 'The unit circles of three norms: the points with $\\Vert\\mathbf{w}\\Vert=1$. Only the L1 circle has corners on the axes.', 'f211s.png')
cap('f212.png', 'Figure 2.1-2', 'The smallest error contour reaching each region: a corner of the diamond, where $w_1=0$, and a point of the disk with both weights nonzero.', 'f212s.png')
cap('f221.png', 'Figure 2.2-1', 'Top: lines below $|w|$ through its corner; their slopes are subgradients. Bottom: the minimizer of Eq. 2.2-4 for $\\lambda=1$ and the ridge minimizer.', 'f221s.png')
cap('f231.png', 'Figure 2.3-1', 'The five losses of Eq. 2.3-3 against the margin. All except the zero-one loss are convex.', 'f231s.png')
cap('f241.png', 'Figure 2.4-1', 'Softmax probabilities as the score $z_1$ varies. The dotted line marks $z_1=2$, the scores of Example 2.4-1.', 'f241s.png')
cap('f251.png', 'Figure 2.5-1', 'Word probabilities of the two classes of the slate “Smoothing by hand”, without smoothing (grey) and with Laplace smoothing (blue). Smoothing removes the zeros.', 'f251s.png')
cap('f261.png', 'Figure 2.6-1', 'The five points of Example 2.6-1 and contours of constant Mahalanobis distance $\\Delta$ = 1, 2, 3, 4. Both squares lie 2.83 from the mean.', 'f261s.png')
cap('f271.png', 'Figure 2.7-1', 'The matrix $S$ of Example 2.6-1 maps the unit circle (dashed) onto an ellipse. The eigenvectors keep their direction and are scaled by 4.5 and 0.5.', 'f271s.png')
cap('f281.png', 'Figure 2.8-1', 'Contours of $\\mathbf{u}^{\\mathsf{T}}S\\mathbf{u}$ and the constraint circle. Where a contour touches the circle, both gradients are normal to it, and $\\mathbf{u}$ is an eigenvector.', 'f281s.png')
