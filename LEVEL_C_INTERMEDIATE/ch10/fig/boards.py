"""The slates in the sidebar of Chapter 10: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bPush': [('h', 'The push-through identity'),
           ('t', 'Multiply out both sides:'),
           ('m', r'$(X^{\mathsf{T}}X+\lambda I_p)X^{\mathsf{T}}=X^{\mathsf{T}}XX^{\mathsf{T}}+\lambda X^{\mathsf{T}}$'),
           ('m', r'$\qquad=X^{\mathsf{T}}(XX^{\mathsf{T}}+\lambda I_n)$'),
           ('t', 'For $\\lambda>0$ both brackets are positive definite, hence invertible. Multiply on the left by $(X^{\\mathsf{T}}X+\\lambda{}I_p)^{-1}$ and on the right by $(XX^{\\mathsf{T}}+\\lambda{}I_n)^{-1}$.')],
 'bResid': [('h', 'Coefficients are residuals'),
            ('t', 'Setting the gradient of Eq. 10.2-1 to zero gives'),
            ('m', r'$\lambda\hat{\mathbf{w}}=X^{\mathsf{T}}(\mathbf{y}-X\hat{\mathbf{w}})$'),
            ('t', 'so $\\hat{\\mathbf{w}}=X^{\\mathsf{T}}\\boldsymbol{\\alpha}$ with $\\boldsymbol{\\alpha}=(\\mathbf{y}-X\\hat{\\mathbf{w}})/\\lambda$, the residuals divided by $\\lambda$. Substituting $X\\hat{\\mathbf{w}}=XX^{\\mathsf{T}}\\boldsymbol{\\alpha}$ gives $(XX^{\\mathsf{T}}+\\lambda{}I_n)\\boldsymbol{\\alpha}=\\mathbf{y}$.')],
 'bRep': [('h', 'Why the span suffices'),
          ('t', 'Split $\\mathbf{w}=\\mathbf{u}+\\mathbf{v}$, with $\\mathbf{u}$ in the span of the $\\phi(\\mathbf{x}_i)$ and $\\mathbf{v}$ orthogonal to every $\\phi(\\mathbf{x}_i)$. Then'),
          ('m', r'$\mathbf{w}^{\mathsf{T}}\phi(\mathbf{x}_i)=\mathbf{u}^{\mathsf{T}}\phi(\mathbf{x}_i)$'),
          ('t', 'so the loss does not depend on $\\mathbf{v}$, while $\\Vert\\mathbf{w}\\Vert^2=\\Vert\\mathbf{u}\\Vert^2+\\Vert\\mathbf{v}\\Vert^2$ grows with it. The minimizer has $\\mathbf{v}=\\mathbf{0}$.')],
 'bBias': [('h', 'Bias and variance'),
           ('t', 'With $x_i=x-ht$ and a Taylor series of $p$,'),
           ('m', r'$\mathrm{E}\,\hat p_h(x)=\int\kappa(t)\,p(x-ht)\,dt$'),
           ('m', r'$\ \approx p(x)-hp^{\prime}(x)\!\int\! t\kappa+\frac{h^2}{2}p^{\prime\prime}(x)\mu_2$'),
           ('t', 'and $\\int{}t\\kappa=0$ by symmetry. The $n$ terms are independent, and $\\kappa_h^2$ concentrates near $x$, so $\\mathrm{Var}\\,\\hat{p}_h\\approx{}p(x)R/(nh)$.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
