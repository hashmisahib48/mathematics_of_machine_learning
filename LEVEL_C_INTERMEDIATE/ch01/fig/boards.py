"""The slate in the sidebar of Chapter 1 (numbers from verify/checks.txt)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'b1': [('h', 'The variance of an average'),
        ('t', r'Let the $B$ predictions $f_b$ have variance $\sigma^2$ and pairwise correlation $\rho$, so that each of the $B(B-1)$ covariances is $\rho\sigma^2$. Then'),
        ('m', r'$\mathrm{Var}\sum_{b=1}^{B} f_b = B\sigma^2 + B(B-1)\,\rho\sigma^2$'),
        ('t', r'and dividing by $B^2$ gives Eq. 1.4-4. With $\sigma^2=4$, $\rho=0.25$ and $B=10$ it is 1 + 0.3 = 1.3, against 4 for one tree.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
