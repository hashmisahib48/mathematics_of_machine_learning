"""The slates in the sidebar of Chapter 4: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bSets': [('h', 'Distances between two sets'),
           ('t', '$A=\\{(0,0),(0,2)\\}$, $B=\\{(3,0),(5,0)\\}$. The four point distances are'),
           ('m', r'$3,\quad 5,\quad \sqrt{13}=3.606$'), ('m', r'$\sqrt{29}=5.385$'),
           ('m', r'$D_{\mathrm{single}}=3,\quad D_{\mathrm{complete}}=5.385$'),
           ('m', r'$D_{\mathrm{average}}=16.991/4=4.248$'),
           ('t', 'The centroids $(0,1)$ and $(4,0)$ are 4.123 apart, so'),
           ('m', r'$\Delta=\dfrac{2\cdot 2}{4}\,(17)=17$'), ('m', r'$d_W=\sqrt{34}=5.831$')],
 'bHuy': [('h', 'Spread about another point'),
          ('t', 'For any point $\\mathbf{c}$, write $\\mathbf{x}_i-\\mathbf{c}=(\\mathbf{x}_i-\\mathbf{m}_A)+(\\mathbf{m}_A-\\mathbf{c})$ and square. The cross term'),
          ('m', r'$2(\mathbf{m}_A-\mathbf{c})^{\mathsf{T}}\sum_{i\in A}(\mathbf{x}_i-\mathbf{m}_A)=0$'),
          ('t', 'vanishes, since deviations from a mean sum to zero:'),
          ('m', r'$\sum_{i\in A}\Vert\mathbf{x}_i-\mathbf{c}\Vert^2=\mathrm{SSE}(A)+n_A\Vert\mathbf{m}_A-\mathbf{c}\Vert^2$')],
 'bWard': [('h', 'The merge cost'),
           ('t', 'With $N=n_A+n_B$, the merged mean lies on the segment between the two means:'),
           ('m', r'$\mathbf{m}_A-\mathbf{m}=\dfrac{n_B}{N}(\mathbf{m}_A-\mathbf{m}_B)$'),
           ('m', r'$\mathbf{m}_B-\mathbf{m}=-\dfrac{n_A}{N}(\mathbf{m}_A-\mathbf{m}_B)$'),
           ('t', 'so the two extra terms of Eq. 4.2-3 add to'),
           ('m', r'$\dfrac{n_An_B^2+n_Bn_A^2}{N^2}\,\Vert\mathbf{m}_A-\mathbf{m}_B\Vert^2$'),
           ('t', 'and $n_An_B(n_B+n_A)/N^2=n_An_B/N$, which is Eq. 4.2-4.')],
 'bMinMax': [('h', 'Single, complete, average'),
             ('t', 'For two numbers $a$ and $b$,'),
             ('m', r'$\min(a,b)=\dfrac{a+b}{2}-\dfrac{|a-b|}{2}$'),
             ('m', r'$\max(a,b)=\dfrac{a+b}{2}+\dfrac{|a-b|}{2}$'),
             ('t', 'The closest pair between $k$ and $i\\cup j$ lies in $(k,i)$ or in $(k,j)$. For the average, the $n_k(n_i+n_j)$ pairs split into the $n_kn_i$ pairs of $D(k,i)$ and the $n_kn_j$ pairs of $D(k,j)$.')],
 'bCent': [('h', 'A mean of two means'),
           ('t', 'Put weights $w_i=n_i/n_{ij}$ and $w_j=n_j/n_{ij}$ on the points $\\mathbf{m}_i$ and $\\mathbf{m}_j$, with mean $\\mathbf{m}_{ij}$. Spread about $\\mathbf{m}_k$ (slate above, with weights):'),
           ('m', r'$w_i\Vert\mathbf{m}_k-\mathbf{m}_i\Vert^2+w_j\Vert\mathbf{m}_k-\mathbf{m}_j\Vert^2$'),
           ('m', r'$=\Vert\mathbf{m}_k-\mathbf{m}_{ij}\Vert^2+w_iw_j\Vert\mathbf{m}_i-\mathbf{m}_j\Vert^2$'),
           ('t', 'The last term is the spread of the two weighted points about their mean.')],
 'bSub': [('h', 'Substituting the costs'),
          ('t', 'By Eq. 4.2-4,'),
          ('m', r'$\Vert\mathbf{m}_k-\mathbf{m}_i\Vert^2=\dfrac{n_k+n_i}{n_kn_i}\,\Delta(k,i)$'),
          ('t', 'and likewise for $(k,j)$ and $(i,j)$. Multiply Eq. 4.2-8 by $n_kn_{ij}/T$, which turns its left side into $\\Delta(k,i\\cup j)$.'),
          ('t', 'Each coefficient simplifies, for example'),
          ('m', r'$\dfrac{n_kn_{ij}}{T}\,\dfrac{n_i}{n_{ij}}\,\dfrac{n_k+n_i}{n_kn_i}=\dfrac{n_k+n_i}{T}$'),
          ('t', 'with $T=n_k+n_i+n_j$.')],
 'bMono': [('h', 'Heights never decrease'),
           ('t', 'When $i$ and $j$ merge, $D(i,j)$ is the smallest entry, so $D(k,i)\\geq D(i,j)$ and $D(k,j)\\geq D(i,j)$. A minimum, a maximum or a weighted mean of the two is then $\\geq D(i,j)$. For Ward, Eq. 4.2-9 gives'),
           ('m', r'$T\,\Delta(k,i\cup j)\ \geq$'), ('m', r'$(n_k+n_i+n_k+n_j-n_k)\,\Delta(i,j)$'),
           ('t', 'and the bracket is $T$. No new entry falls below the last height.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
