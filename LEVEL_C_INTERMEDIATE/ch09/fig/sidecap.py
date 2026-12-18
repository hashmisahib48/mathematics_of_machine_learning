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
cap('f911.png', 'Figure 9.1-1', r'The XOR points, all four support vectors (ringed), the boundary $x_1x_2=0$ and the edges $x_1x_2=\pm 1$ of the street of the kernel SVM with $(\mathbf{x}^{\mathsf{T}}\mathbf{z}+1)^2$.', 'f911s.png')
cap('f941.png', 'Figure 9.4-1', r'The tubes of Example 9.4-3 with $C=1$; support vectors ringed, red segments the slacks of points 2 and 3.', 'f941s.png')
cap('f971.png', 'Figure 9.7-1', r'Ten-fold cross-validated accuracy (%) of the RBF SVC on the standardized breast tumors over a grid of $C$ and $\gamma$; best in bold.', 'f971s.png')
cap('f972.png', 'Figure 9.7-2', r'SVR on the Engel data with $C=1000$ and $\varepsilon=50$ on the standardized income, its tube (shaded), support vectors (red) and the least-squares line.', 'f972s.png')
cap('pj1.png', 'Figure P9-1', r'The 178 wines on standardized alcohol and flavanoids by cultivar; the five wines of the table are ringed.', 'pj1s.png')
cap('pj2.png', 'Figure P9-2', r'The 32 students by GPA and TUCE, colored by GRADE, with PSI participants as triangles; the students of the table are ringed.', 'pj2s.png')
cap('pj3.png', 'Figure P9-3', r'Stack loss against air flow for the 21 days; the runs of the table are labeled in red.', 'pj3s.png')
