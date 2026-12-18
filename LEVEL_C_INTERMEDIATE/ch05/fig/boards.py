"""The slates in the sidebar of Chapter 5: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bCdf': [('h', 'Sampling by cumulative sums'),
          ('t', 'The intervals $(S_{i-1},S_i]$ tile $(0,S_n]$, and interval $i$ has length $S_i-S_{i-1}=D_i^2$. A uniform $u$ on $(0,S_n)$ falls in it with probability'),
          ('m', r'$P(i^*=i)=\dfrac{S_i-S_{i-1}}{S_n}=\dfrac{D_i^2}{S_n}$'),
          ('t', 'which is Eq. 5.2-2. An observation already chosen has $D_i^2=0$: its interval is empty.')],
 'bGrad': [('h', 'Gradient of one term'),
           ('t', 'With the assignments fixed, $\\Vert\\mathbf{x}-\\mathbf{c}\\Vert^2=(\\mathbf{x}-\\mathbf{c})^{\\mathsf{T}}(\\mathbf{x}-\\mathbf{c})$ has gradient'),
           ('m', r'$\nabla_{\mathbf{c}}\,\Vert\mathbf{x}-\mathbf{c}\Vert^2=-2(\mathbf{x}-\mathbf{c})$'),
           ('t', 'Only the $m_k$ observations of $B_k$ depend on $\\mathbf{c}_k$; the minimum over $k$ only selects which terms these are.')],
 'bNewton': [('h', 'Why the rate 1/(2N)'),
             ('t', 'Let $\\mathbf{c}_k$ be the mean of the $N_k-m_k$ observations assigned so far. Their squared distances, with the $m_k$ new ones, form'),
             ('m', r'$Q(\mathbf{c})=\sum_{\mathrm{all}\ N_k}\Vert\mathbf{x}_i-\mathbf{c}\Vert^2$'),
             ('t', 'with Hessian $2N_k\\mathbf{I}$. The old terms have zero gradient at $\\mathbf{c}_k$, so $\\nabla Q$ is the batch gradient, and one Newton step'),
             ('m', r'$\mathbf{c}_k-\dfrac{1}{2N_k}\nabla Q$'),
             ('t', 'lands on the minimum of $Q$: the mean of all $N_k$ observations.')],
 'bSeq': [('h', 'One at a time'),
          ('t', 'Feed the batch one observation at a time, each with $N\\leftarrow N+1$ and Eq. 5.2-8. By induction, after $N$ observations'),
          ('m', r'$\mathbf{c}=\dfrac{N_0\mathbf{c}_0+\mathbf{x}_1+\cdots+\mathbf{x}_{N-N_0}}{N}$'),
          ('t', 'the same as Eq. 5.2-7 for the whole batch. With $N_0=0$ the starting center is forgotten after the first batch.')],
 'bGain': [('h', 'The gain of a split'),
           ('t', 'Read Eq. 4.2-4 backward: merging $A_1$ and $A_2$ raises the SSE by $\\Delta(A_1,A_2)$, so splitting $A$ into them lowers it by the same amount. The other clusters do not change, hence'),
           ('m', r'$J_K=J_{K-1}-\Delta(A_1,A_2)$'),
           ('t', '2-means seeks the split of $A$ with the largest $\\Delta$.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
