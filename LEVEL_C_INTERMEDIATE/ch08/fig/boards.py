"""The slates in the sidebar of Chapter 8: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bDist': [('h', 'Distance to the hyperplane'),
           ('t', 'Write $\\mathbf{x}=\\mathbf{x}_H+t\\,\\mathbf{w}/\\Vert\\mathbf{w}\\Vert$ with $\\mathbf{x}_H$ on $H$, so $f(\\mathbf{x}_H)=0$. Then'),
           ('m', r'$f(\mathbf{x})=\mathbf{w}^{\mathsf{T}}\mathbf{x}_H+b+t\,\Vert\mathbf{w}\Vert=t\,\Vert\mathbf{w}\Vert$'),
           ('t', 'and the signed distance is $t=f(\\mathbf{x})/\\Vert\\mathbf{w}\\Vert$.')],
 'bScale': [('h', 'Fixing the scale'),
            ('t', 'For $c>0$, $(c\\mathbf{w},cb)$ gives the same hyperplane and the same $\\gamma_i$, while every $m_i$ is multiplied by $c$. Choose $c$ so that the smallest $m_i$ is 1; then'),
            ('m', r'$\gamma=\min_i\, m_i/\Vert\mathbf{w}\Vert=1/\Vert\mathbf{w}\Vert$'),
            ('t', 'Maximizing $1/\\Vert\\mathbf{w}\\Vert$ is minimizing $\\frac{1}{2}\\Vert\\mathbf{w}\\Vert^2$, which is smooth and convex.')],
 'bHinge': [('h', 'Eliminating the slacks'),
            ('t', 'For fixed $\\mathbf{w}$ and $b$ the constraints say $\\xi_i\\geq 1-m_i$ and $\\xi_i\\geq 0$; the objective grows with $\\xi_i$, so the best choice is'),
            ('m', r'$\xi_i=\max(0,\,1-m_i)$'),
            ('t', 'Dividing the objective by $nC>0$ does not move its minimizer and gives the SGD form.')],
 'bDual': [('h', 'Substituting back'),
           ('t', '$L$ is linear in $b$ and $\\xi_i$, so its minimum is $-\\infty$ unless their coefficients vanish. Expand $L$. By the first condition ${\\sum}_i\\alpha_iy_i\\mathbf{w}^{\\mathsf{T}}\\mathbf{x}_i=\\Vert\\mathbf{w}\\Vert^2$; the $b$ term is $b{\\sum}_i\\alpha_iy_i=0$; the $\\xi_i$ terms are $\\xi_i(C-\\alpha_i-\\mu_i)=0$. What remains is'),
           ('m', r'$\frac{1}{2}\Vert\mathbf{w}\Vert^2-\Vert\mathbf{w}\Vert^2+\sum_i\alpha_i$'),
           ('t', 'with $\\Vert\\mathbf{w}\\Vert^2={\\sum}_i{\\sum}_j\\alpha_i\\alpha_jy_iy_j\\mathbf{x}_i^{\\mathsf{T}}\\mathbf{x}_j$. $\\mu_i\\geq 0$ becomes $\\alpha_i\\leq C$.')],
 'bGap': [('h', 'Primal equals dual'),
          ('t', 'Summing $\\alpha_i[m_i-1+\\xi_i]=0$ over $i$ and using ${\\sum}_i\\alpha_iy_i=0$:'),
          ('m', r'$\Vert\mathbf{w}\Vert^2=\sum_i\alpha_i-\sum_i\alpha_i\xi_i$'),
          ('t', 'and $\\alpha_i\\xi_i=C\\xi_i$ by the second condition. Hence $P=\\frac{1}{2}\\Vert\\mathbf{w}\\Vert^2+C{\\sum}\\xi_i={\\sum}\\alpha_i-\\frac{1}{2}\\Vert\\mathbf{w}\\Vert^2=D$.')],
 'bCoord': [('h', 'One coordinate'),
            ('t', 'Change only $\\alpha_i$ by $d$. The objective of Eq. 8.2-15 changes by'),
            ('m', r'$G_i\,d+\frac{1}{2}\tilde Q_{ii}\,d^2,\quad G_i=(\tilde Q\alpha)_i-1$'),
            ('t', 'and $(\\tilde Q\\alpha)_i=y_i\\tilde{\\mathbf{w}}^{\\mathsf{T}}\\tilde{\\mathbf{x}}_i$. The parabola is least at $d=-G_i/\\tilde Q_{ii}$; a convex function of one variable on $[0,C]$ is least at the clipped point.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
