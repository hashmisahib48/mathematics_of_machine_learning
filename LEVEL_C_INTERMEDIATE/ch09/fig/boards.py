"""The slates in the sidebar of Chapter 9: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bPoly': [('h', 'Expanding the square'),
           ('t', 'With $s=x_1z_1+x_2z_2$,'),
           ('m', r'$(\gamma s+r)^2=r^2+2\gamma r\,s+\gamma^2s^2$'),
           ('t', 'and $s^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2$. Each of the six terms is a product of one function of $\\mathbf{x}$ and the same function of $\\mathbf{z}$; these functions are the entries of $\\phi$.')],
 'bRBF': [('h', 'An infinite feature map'),
          ('t', 'In one dimension, $(x-z)^2=x^2+z^2-2xz$ and the exponential series give'),
          ('m', r'$e^{-\gamma(x-z)^2}=\sum_{k=0}^{\infty}\phi_k(x)\,\phi_k(z)$'),
          ('t', 'with $\\phi_k(x)=e^{-\\gamma{}x^2}\\sqrt{(2\\gamma)^k/k!}\\,x^k$: no finite $\\phi$ reproduces the RBF kernel.')],
 'bStep': [('h', 'The two-variable step'),
           ('t', 'The step keeps $y_i\\alpha_i+y_j\\alpha_j$ fixed, since $y_i^2=y_j^2=1$. Along $\\mathbf{d}$ with $d_i=y_i$, $d_j=-y_j$:'),
           ('m', r'$\mathbf{G}^{\mathsf{T}}\mathbf{d}=y_iG_i-y_jG_j=-b_{ij}$'),
           ('t', 'and $\\mathbf{d}^{\\mathsf{T}}Q\\mathbf{d}=K_{ii}+K_{jj}-2K_{ij}=a_{ij}$. A quadratic changes by $\\mathbf{G}^{\\mathsf{T}}\\mathbf{d}\\,t+\\frac{1}{2}\\mathbf{d}^{\\mathsf{T}}Q\\mathbf{d}\\,t^2$; its least value, $-b_{ij}^2/(2a_{ij})$, is at $t=b_{ij}/a_{ij}$.')],
 'bNu': [('h', 'Why nu bounds both'),
         ('t', 'Every margin error has $\\xi_i>0$, so $\\alpha_i=1/n$ by complementary slackness. With $\\sum\\alpha_i=\\nu$:'),
         ('m', r'$\frac{1}{n}\,\#\{\mathrm{errors}\}\leq\sum_i\alpha_i=\nu$'),
         ('t', 'and, since no $\\alpha_i$ exceeds $1/n$, at least $\\nu n$ of them are positive.')],
 'bSVR': [('h', 'The SVR dual'),
          ('t', 'Multipliers $\\alpha_i,\\alpha_i^*$ go with the two tube constraints. Setting the derivatives of the Lagrangian to zero gives'),
          ('m', r'$\mathbf{w}=\sum_i\beta_i\phi(\mathbf{x}_i),\ \ \sum_i\beta_i=0$'),
          ('t', 'and $\\alpha_i,\\alpha_i^*\\leq C$. Substituting, as in §8.2, leaves Eq. 9.2-13. Both constraints cannot be tight at once when $\\varepsilon>0$, so $\\alpha_i\\alpha_i^*=0$ and $|\\beta_i|=\\alpha_i+\\alpha_i^*$.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
