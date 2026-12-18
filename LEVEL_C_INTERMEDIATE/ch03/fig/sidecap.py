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
cap('f31.png', 'Figure 3.1-1', r'The six flowers (blue), their mean (cross), the first principal axis $\mathbf{v}_1$ and the second $\mathbf{v}_2$. Red segments join each flower to its projection, the point rebuilt from one score.', 'f31s.png')
cap('f32.png', 'Figure 3.2-1', r'Variance of the projections of the six flowers on a unit vector at each angle. It is largest along $\mathbf{v}_1$ (24.3 degrees) and smallest at right angles to it; the two extremes are the eigenvalues of $S$.', 'f32s.png')
cap('f34.png', 'Figure 3.4-1', 'Example 3.4-3. Truncated SVD fits a line through the origin (red), which leans toward the mean (dotted); PCA fits a line through the mean (navy).', 'f34s.png')
cap('f371.png', 'Figure 3.7-1', 'Digits. Top: cumulative explained variance ratio; 21 and 29 components keep 90 % and 95 %. Bottom: the first image rebuilt from $k$ components.', 'f371s.png')
cap('f372.png', 'Figure 3.7-2', 'The 178 wines in the first two principal components of the standardized measurements. PCA never sees the cultivars, yet they form three groups.', 'f372s.png')
cap('f373.png', 'Figure 3.7-3', 'Score on the first component of nine standardized quarterly growth rates, 1959 to 2009. The three lowest dips are marked.', 'f373s.png')
cap('pj1.png', 'Figure P3-1', 'Longley data. Eigenvalues of the correlation matrix of the six features, on a logarithmic scale.', 'pj1s.png')
cap('pj2.png', 'Figure P3-2', 'Linnerud data. Scores of the 20 men on the first two components of the six standardized variables, with the loadings (arrows, times 3).', 'pj2s.png')
cap('pj3.png', 'Figure P3-3', 'Breast-cancer data. Explained variance ratios of the first six components of the 30 standardized features, from the table.', 'pj3s.png')
