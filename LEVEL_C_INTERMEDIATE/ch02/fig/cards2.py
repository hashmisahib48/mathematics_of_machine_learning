"""Two-line section cards for the long section titles of Chapter 2: the card of lib/gfx.section_card,
drawn taller (same parts, colours and proportions)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from gfx import _canvas, _save, shade, tint, GOLD, SERIF, FancyBboxPatch, Circle, Rectangle
C = '#1A3F7A'
def card2(label, k, n, c, out, H=200):
    W = 1687
    fig, ax = _canvas(W, H)
    rr = 'round,pad=0,rounding_size=10'
    ax.add_patch(FancyBboxPatch((8, 14), W - 9, H - 16, boxstyle=rr, fc=shade(c, 0.55), ec='none'))
    ax.add_patch(FancyBboxPatch((4, 8), W - 12, H - 18, boxstyle=rr, fc=tint(c, 0.4), ec='none'))
    ax.add_patch(FancyBboxPatch((2, 2), W - 14, H - 22, boxstyle=rr, fc='white', ec=tint(c, 0.6), lw=1.1))
    ax.add_patch(Rectangle((3, H - 26), W - 16, 5, fc=tint(c, 0.82), ec='none'))
    ax.add_patch(Rectangle((4, 8), 28, H - 32, fc=c, ec='none'))
    ax.plot([17, 17], [12, H - 28], color=GOLD, lw=0.7, ls=(0, (3, 2.2)))
    cx, cy, r = 107, (H - 20) / 2 + 1, 41
    ax.add_patch(Circle((cx + 3, cy + 4), r + 1, fc=shade(c, 0.6), ec='none'))
    ax.add_patch(Circle((cx, cy), r, fc=c, ec=GOLD, lw=1.6))
    ax.add_patch(Circle((cx, cy), r - 9, fc='none', ec=GOLD, lw=0.6, ls=(0, (3, 2))))
    ax.text(cx, cy + 1, label, ha='center', va='center', color='white', fontsize=8.6, family=SERIF, weight='bold')
    gap = 26.6; x0 = 1536 - gap * (n - 1)
    for i in range(n):
        x = x0 + i * gap
        if i + 1 == k: ax.add_patch(Circle((x, cy + 1), 8.8, fc=c, ec='none'))
        else: ax.add_patch(Circle((x, cy + 1), 5.8, fc=(c if i + 1 < k else tint(c, 0.55)), ec='none'))
    _save(fig, out)
for lab, k in [('2.2', 2), ('2.3', 3), ('2.5', 5), ('2.6', 6)]:
    card2(lab, k, 6, C, os.path.join(HERE, '..', 'assets', f'sec2_{lab}.png'))
print('ok')
