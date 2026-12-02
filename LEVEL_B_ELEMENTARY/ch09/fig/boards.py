"""The slates in the sidebar of Chapter 9: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bLog': [('h', 'Logarithm of the density'),
          ('t', 'By Eq. 2.6-4, the logarithm of Eq. 9.2-1 is a sum of three terms:'),
          ('m', r'$\ln f_k=-\frac{p}{2}\ln 2\pi-\frac{1}{2}\ln|\Sigma_k|-\frac{1}{2}\Delta_k^2$'),
          ('t', 'Add $\\ln\\pi_k$. The first term is the same for every class, so it cannot change which class is largest, and it cancels in Eq. 9.2-3.')],
 'bExp': [('h', 'Expanding the square'),
          ('t', 'Multiply out with $A=\\Sigma_k^{-1}$:'),
          ('m', r'$(\mathbf{x}-\boldsymbol{\mu})^{\mathsf{T}}A(\mathbf{x}-\boldsymbol{\mu})$'),
          ('m', r'$=\mathbf{x}^{\mathsf{T}}\!A\mathbf{x}-2\boldsymbol{\mu}^{\mathsf{T}}\!A\mathbf{x}+\boldsymbol{\mu}^{\mathsf{T}}\!A\boldsymbol{\mu}$'),
          ('t', 'The two middle terms are equal numbers because $A$ is symmetric: $\\mathbf{x}^{\\mathsf{T}}\\!A\\boldsymbol{\\mu}=\\boldsymbol{\\mu}^{\\mathsf{T}}\\!A\\mathbf{x}$.')],
 'bTwo': [('h', 'Two classes'),
          ('t', 'Subtract $\\delta_0$ from $\\delta_1$ of Eq. 9.2-5:'),
          ('m', r'$\mathbf{w}=\Sigma^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_0)$'),
          ('t', 'and, since $\\Sigma^{-1}$ is symmetric,'),
          ('m', r'$b_1-b_0=-\frac{1}{2}\mathbf{w}^{\mathsf{T}}(\boldsymbol{\mu}_0+\boldsymbol{\mu}_1)+\ln\frac{\pi_1}{\pi_0}$'),
          ('t', 'By Eq. 9.2-3 the difference of two discriminants is the log-odds.')],
 'bMLE': [('h', 'The mean is the estimate'),
          ('t', 'The log-likelihood of class $k$ depends on $\\boldsymbol{\\mu}_k$ only through'),
          ('m', r'$-\frac{1}{2}\sum_i(\mathbf{x}_i-\boldsymbol{\mu}_k)^{\mathsf{T}}\Sigma_k^{-1}(\mathbf{x}_i-\boldsymbol{\mu}_k)$'),
          ('t', 'Its gradient, $\\Sigma_k^{-1}\\sum_i(\\mathbf{x}_i-\\boldsymbol{\\mu}_k)$, is zero at the class mean. The same calculation with respect to $\\Sigma_k$ gives the average outer product, divisor $n_k$.')],
 'bRay': [('h', 'Maximizing a ratio'),
          ('t', 'Write $J=a/b$ with $a=\\mathbf{v}^{\\mathsf{T}}S_B\\mathbf{v}$ and $b=\\mathbf{v}^{\\mathsf{T}}S_W\\mathbf{v}$. The quotient rule and $\\nabla(\\mathbf{v}^{\\mathsf{T}}S\\mathbf{v})=2S\\mathbf{v}$ give'),
          ('m', r'$\nabla J=\frac{2}{b}\left(S_B\mathbf{v}-J\,S_W\mathbf{v}\right)$'),
          ('t', 'Zero gradient: $S_B\\mathbf{v}=J\\,S_W\\mathbf{v}$. Multiplying $\\mathbf{v}$ by a number leaves $J$ unchanged, so the length is fixed by $\\mathbf{v}^{\\mathsf{T}}S_W\\mathbf{v}=1$.')],
 'bSB2': [('h', 'Two classes'),
          ('t', 'With $\\mathbf{d}=\\boldsymbol{\\mu}_1-\\boldsymbol{\\mu}_0$ the deviations from $\\bar{\\boldsymbol{\\mu}}$ are'),
          ('m', r'$\boldsymbol{\mu}_0-\bar{\boldsymbol{\mu}}=-\pi_1\mathbf{d},\quad \boldsymbol{\mu}_1-\bar{\boldsymbol{\mu}}=\pi_0\mathbf{d}$'),
          ('m', r'$S_B=(\pi_0\pi_1^2+\pi_1\pi_0^2)\,\mathbf{d}\mathbf{d}^{\mathsf{T}}=\pi_0\pi_1\mathbf{d}\mathbf{d}^{\mathsf{T}}$'),
          ('t', 'Then $S_B\\mathbf{v}$ points along $\\mathbf{d}$, so $S_W\\mathbf{v}\\propto\\mathbf{d}$ and $\\mathbf{v}\\propto\\Sigma^{-1}\\mathbf{d}$.')],
 'bInv': [('h', 'Inverse of a 2 x 2 matrix'),
          ('m', r'$(a,\ b;\ b,\ c)^{-1}$'),
          ('m', r'$=\frac{1}{ac-b^2}\,(c,\ -b;\ -b,\ a)$'),
          ('t', 'Swap the diagonal, change the sign of the off-diagonal entry, divide by the determinant. Semicolons separate the rows.')],
 'bQ': [('h', 'Why QDA is so sure'),
        ('t', 'The four versicolors have petal widths 1.3 to 1.5 cm, variance 0.0069. Flower 71 is 0.375 cm wide of their mean, about 4.5 standard deviations: four flowers cannot tell QDA that wider versicolors exist.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
