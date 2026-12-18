"""The slates in the sidebar of Chapter 11: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bVar': [('h', 'The variance of an average'),
          ('t', 'The variance of a sum is the sum of all covariances:'),
          ('m', r'$\mathrm{Var}\sum_b f_b=\sum_b\mathrm{Var}\,f_b+\sum_{b\neq b^{\prime}}\mathrm{Cov}(f_b,f_{b^{\prime}})$'),
          ('m', r'$\qquad=B\sigma^2+B(B-1)\,\rho\sigma^2$'),
          ('t', 'Divide by $B^2$:'),
          ('m', r'$\mathrm{Var}\,\bar f_B=\rho\sigma^2+(1-\rho)\,\sigma^2/B$')],
 'bOOB': [('h', 'The limit of (1 − 1/n)ⁿ'),
          ('t', 'Each of the $n$ draws misses $i$ with probability $1-1/n$, independently. Take logarithms and expand $\\ln(1-u)=-u-u^2/2-\\dots$:'),
          ('m', r'$n\ln\!\left(1-\frac{1}{n}\right)=-1-\frac{1}{2n}-\frac{1}{3n^2}-\dots$'),
          ('t', 'which tends to $-1$. The expected number of distinct observations is the sum over $i$ of $P(c_{ib}>0)$.')],
}
if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
