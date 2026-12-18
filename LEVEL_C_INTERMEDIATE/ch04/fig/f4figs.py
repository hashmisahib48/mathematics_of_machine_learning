"""Figures 4.1-1, 4.2-1 (sidebar), 4.7-1 (main column) and 4.7-2 (sidebar)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from figstyle import *
from matplotlib.patches import Ellipse
import statsmodels.api as sm
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, set_link_color_palette
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
P = lambda n: os.path.join(HERE, 'png', n)
def sty(ax, xl, yl, fs=7):
    ax.set_xlabel(xl, fontsize=fs); ax.set_ylabel(yl, fontsize=fs); ax.tick_params(labelsize=6.3, length=2.2)
X = np.array([[0, 0], [1, 0], [2, 2], [4, 2], [5, 5]], float)
# ---- 4.1-1: the five points and two dendrograms
fig = plt.figure(figsize=(2.05, 3.0), dpi=300)
ax = fig.add_axes([0.16, 0.66, 0.8, 0.32])
ax.add_patch(Ellipse((0.5, 0), 1.9, 0.9, fc=LB, ec=BLUE, lw=0.7))
ax.add_patch(Ellipse((3, 2), 2.9, 1.0, fc='#FDEBD0', ec=OR, lw=0.7))
ax.plot(X[:, 0], X[:, 1], 'o', ms=4, color=NAVY)
for i, (a, b) in enumerate(X): ax.text(a + 0.22, b + 0.25, str(i + 1), fontsize=6.5, color=NAVY)
ax.set_xlim(-0.8, 6); ax.set_ylim(-0.8, 5.8); ax.set_aspect('equal'); sty(ax, '$x_1$', '$x_2$')
for k, (L, c, ttl) in enumerate([('single', BLUE, 'single linkage'), ('complete', RED, 'complete linkage')]):
    ax = fig.add_axes([0.16, 0.36 - 0.3 * k + 0.02, 0.8, 0.22])
    dendrogram(linkage(X, L), ax=ax, labels=['1', '2', '3', '4', '5'], color_threshold=0, above_threshold_color=c)
    ax.tick_params(labelsize=6.3, length=2.2); ax.set_ylim(0, 9.4); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_ylabel('height $h$', fontsize=7)
    ax.text(0.98, 0.99, ttl, transform=ax.transAxes, fontsize=6.6, va='top', ha='right', color=c)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.savefig(P('f411.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 4.2-1: what each linkage measures between two sets
A = np.array([[0, 0], [0, 2.]]); B = np.array([[3, 0], [5, 0.]])
fig, ax = plt.subplots(figsize=(2.05, 1.45), dpi=300)
for a in A:
    for b in B: ax.plot([a[0], b[0]], [a[1], b[1]], color='#BBBBBB', lw=0.6, ls=':', zorder=1)
ax.plot([0, 3], [0, 0], color=BLUE, lw=1.4, label='single (closest pair)')
ax.plot([0, 5], [2, 0], color=RED, lw=1.4, label='complete (farthest pair)')
ax.plot([0, 4], [1, 0], color=GREEN, lw=1.2, ls='--', label='Ward (centroids)')
ax.plot(A[:, 0], A[:, 1], 'o', ms=5, color=BLUE, zorder=3); ax.plot(B[:, 0], B[:, 1], 's', ms=5, color=OR, zorder=3)
ax.plot([0, 4], [1, 0], 'x', ms=6, color=GREEN, mew=1.4, zorder=4)
ax.text(-0.45, 1.0, '$A$', fontsize=8, ha='center', va='center'); ax.text(4, -0.55, '$B$', fontsize=8, ha='center', va='center')
ax.set_xlim(-0.8, 5.6); ax.set_ylim(-0.9, 3.6); ax.set_aspect('equal'); ax.axis('off')
ax.legend(fontsize=5.6, loc='upper right', handlelength=1.6, borderaxespad=0.1)
fig.tight_layout(pad=0.1); fig.savefig(P('f421.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 4.7-1: Ward dendrogram of the 51 states
AB = {'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR', 'California': 'CA', 'Colorado': 'CO', 'Connecticut': 'CT',
      'Delaware': 'DE', 'District of Columbia': 'DC', 'Florida': 'FL', 'Georgia': 'GA', 'Hawaii': 'HI', 'Idaho': 'ID', 'Illinois': 'IL',
      'Indiana': 'IN', 'Iowa': 'IA', 'Kansas': 'KS', 'Kentucky': 'KY', 'Louisiana': 'LA', 'Maine': 'ME', 'Maryland': 'MD',
      'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN', 'Mississippi': 'MS', 'Missouri': 'MO', 'Montana': 'MT',
      'Nebraska': 'NE', 'Nevada': 'NV', 'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY',
      'North Carolina': 'NC', 'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK', 'Oregon': 'OR', 'Pennsylvania': 'PA',
      'Rhode Island': 'RI', 'South Carolina': 'SC', 'South Dakota': 'SD', 'Tennessee': 'TN', 'Texas': 'TX', 'Utah': 'UT',
      'Vermont': 'VT', 'Virginia': 'VA', 'Washington': 'WA', 'West Virginia': 'WV', 'Wisconsin': 'WI', 'Wyoming': 'WY'}
df = sm.datasets.statecrime.load_pandas().data; df.index = df.index.str.strip()
Zs = linkage(StandardScaler().fit_transform(df.values), 'ward')
set_link_color_palette([GREEN, BLUE, OR, RED])
fig, ax = plt.subplots(figsize=(4.4, 1.55), dpi=300)
dendrogram(Zs, ax=ax, labels=[AB[s] for s in df.index], color_threshold=7.5, above_threshold_color='#888888', leaf_font_size=4.6)
ax.axhline(7.5, color=GREY, lw=0.6, ls='--'); ax.text(ax.get_xlim()[1] * 0.995, 7.8, '$t=7.5$: four clusters', fontsize=6.2, ha='right', color=GREY)
ax.tick_params(axis='y', labelsize=6.3, length=2.2); ax.tick_params(axis='x', length=0, pad=1.5); ax.set_ylabel('Ward height $d_W$', fontsize=7)
fig.tight_layout(pad=0.15); fig.savefig(P('f471.png'), dpi=300, facecolor='white'); plt.close(fig)
# ---- 4.7-2: wine, truncated Ward dendrogram
Xw, yw = load_wine(return_X_y=True); Zw = linkage(StandardScaler().fit_transform(Xw), 'ward')
set_link_color_palette([BLUE, OR, RED])
fig, ax = plt.subplots(figsize=(2.05, 1.55), dpi=300)
dendrogram(Zw, ax=ax, truncate_mode='lastp', p=12, color_threshold=20, above_threshold_color='#888888', leaf_font_size=5.2, show_contracted=False)
ax.axhline(20, color=GREY, lw=0.6, ls='--'); ax.text(ax.get_xlim()[1] * 0.98, 21, '$t=20$', fontsize=6.2, ha='right', color=GREY)
ax.tick_params(axis='y', labelsize=6.3, length=2.2); ax.tick_params(axis='x', length=0, pad=1.0); ax.set_ylabel('Ward height $d_W$', fontsize=7)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.15); fig.savefig(P('f472.png'), dpi=300, facecolor='white'); plt.close(fig)
print('ok')
