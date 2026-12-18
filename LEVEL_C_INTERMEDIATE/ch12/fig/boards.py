"""The slates in the sidebar of Chapter 12: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bAlpha': [('h', 'The best learner weight'),
            ('t', 'Divide Eq. 12.2-5 by $W$ and set the derivative in $\\alpha$ to zero:'),
            ('m', r'$-e^{-\alpha}(1-\varepsilon)+e^{\alpha}\varepsilon=0$'),
            ('m', r'$e^{2\alpha}=(1-\varepsilon)/\varepsilon$'),
            ('t', 'The second derivative, $e^{-\\alpha}(1-\\varepsilon)+e^{\\alpha}\\varepsilon$, is positive, so this is the minimum.')],
 'bZ': [('h', 'The normalizer'),
        ('t', 'With $e^{\\alpha}=\\sqrt{(1-\\varepsilon)/\\varepsilon}$ and weights that sum to 1,'),
        ('m', r'$Z=(1-\varepsilon)\sqrt{\dfrac{\varepsilon}{1-\varepsilon}}+\varepsilon\sqrt{\dfrac{1-\varepsilon}{\varepsilon}}$'),
        ('m', r'$\ \ =2\sqrt{\varepsilon(1-\varepsilon)}$'),
        ('t', 'The wrong points then carry $\\varepsilon{}e^{\\alpha}/Z=\\sqrt{\\varepsilon(1-\\varepsilon)}/Z=1/2$ of the new weight.')],
 'bBound': [('h', 'Unrolling the weights'),
            ('t', 'Start from $w_i^{(1)}=1/n$ and apply Eq. 12.2-7 $M$ times:'),
            ('m', r'$w_i^{(M+1)}=\dfrac{e^{-y_iF_M(\mathbf{x}_i)}}{n\,Z_1Z_2\cdots Z_M}$'),
            ('t', 'These weights sum to 1, which is the equality. A wrong point has $y_iF_M\\leq{}0$, so $e^{-y_iF_M}\\geq{}1$. Finally $2\\sqrt{\\varepsilon(1-\\varepsilon)}=\\sqrt{1-4\\gamma^2}\\leq{}e^{-2\\gamma^2}$, because $1-u\\leq{}e^{-u}$.')],
 'bPop': [('h', 'The population minimizer'),
          ('t', 'With $p=P(y=1\\,|\\,\\mathbf{x})$, the expected loss is'),
          ('m', r'$p\,e^{-F}+(1-p)\,e^{F}$'),
          ('t', 'Its derivative $-pe^{-F}+(1-p)e^{F}$ vanishes at $e^{2F}=p/(1-p)$.')],
 'bSamme': [('h', 'Codes and the SAMME weight'),
            ('t', 'If $\\mathbf{y}$ and $\\mathbf{g}$ code the same class,'),
            ('m', r'$\mathbf{y}^{\mathsf{T}}\mathbf{g}=1+\dfrac{K-1}{(K-1)^2}=\dfrac{K}{K-1}$'),
            ('t', 'otherwise $-2/(K-1)+(K-2)/(K-1)^2$ $=-K/(K-1)^2$. The stagewise sum is $W[(1-\\varepsilon)e^{-\\beta/(K-1)}+\\varepsilon{}e^{\\beta/(K-1)^2}]$; its derivative in $\\beta$ vanishes at'),
            ('m', r'$\dfrac{K\beta}{(K-1)^2}=\ln\dfrac{1-\varepsilon}{\varepsilon}+\ln(K-1)$')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
