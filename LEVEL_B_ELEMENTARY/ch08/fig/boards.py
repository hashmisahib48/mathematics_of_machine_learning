"""The slates in the sidebar of Chapter 8: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bML': [('h', 'The estimate, Eq. 2.8-4'),
         ('t', 'Maximize $\\sum_j N_{cj}\\ln\\theta_{cj}$ subject to $\\sum_j\\theta_{cj}=1$. The Lagrange condition is'),
         ('m', r'$N_{cj}/\theta_{cj}-\lambda=0,\quad \theta_{cj}=N_{cj}/\lambda$'),
         ('t', 'Summing over $j$ gives $1=N_c/\\lambda$, so $\\lambda=N_c$.')],
 'bPseudo': [('h', 'Pseudo-counts'),
             ('t', 'Eq. 8.2-5 is Eq. 8.2-4 applied to the counts $N_{cj}+\\alpha$: each class behaves as if it had seen every feature $\\alpha$ more times.'),
             ('m', r'$\alpha\to 0:\ \hat\theta_{cj}\to N_{cj}/N_c$'),
             ('m', r'$\alpha\to\infty:\ \hat\theta_{cj}\to 1/p$')],
 'bBern': [('h', 'One Bernoulli factor'),
           ('t', 'For $x\\in\\{0,1\\}$,'),
           ('m', r'$x\ln\theta+(1-x)\ln(1-\theta)$'),
           ('m', r'$=\ln(1-\theta)+x\ln\frac{\theta}{1-\theta}$'),
           ('t', 'Summed over $j$, the first part does not depend on $\\mathbf{x}$ and is computed once per class.')],
 'bTwo': [('h', 'Two classes'),
          ('t', 'With $K=2$ the complement of class 1 is class 2, so $\\tilde\\theta_{1j}=\\hat\\theta_{2j}$ and'),
          ('m', r'$s_1-s_2=\sum_j x_j\ln\frac{\hat\theta_{1j}}{\hat\theta_{2j}}$'),
          ('t', 'the multinomial rule with equal priors.')],
 'bCat': [('h', 'Categories as indicators'),
          ('t', 'Replace $x_j=k$ by $K_j$ indicators with a 1 in place $k$. Then'),
          ('m', r'$\ln\hat\theta_{c,j,x_j}=\sum_{k}[x_j=k]\,\ln\hat\theta_{cjk}$'),
          ('t', 'a multinomial term on the indicator columns, normalized per feature.')],
 'bUnder': [('h', 'Why logarithms'),
            ('t', 'The smallest positive double is about $5\\times10^{-324}=e^{-744.4}$:'),
            ('m', r'$e^{-745}\approx 5\times10^{-324},\quad e^{-746}=0$'),
            ('t', 'A digit image has $L_c\\approx-1100$; $e^{L_c}$ is 0 for every class and the posterior $0/0$.')],
 'bCheck': [('h', 'Check by products'),
            ('t', 'Without logarithms, Example 8.4-1:'),
            ('m', r'$e^{L_{\mathrm{P}}}=\frac{1}{3}\cdot\frac{2}{7}\cdot\frac{16}{49}\cdot\frac{1}{7}=0.004443$'),
            ('m', r'$e^{L_{\mathrm{S}}}=0.002400,\ e^{L_{\mathrm{W}}}=0.000800$'),
            ('t', 'and $0.004443/0.007643=0.5813$.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
