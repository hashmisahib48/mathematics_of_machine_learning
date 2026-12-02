"""The slates in the sidebar of Chapter 7: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bMean': [('h', 'The mean is central'),
           ('t', 'Differentiate the sum of squared distances to a point $\\mathbf{c}$:'),
           ('m', r'$\nabla_{\mathbf{c}}\sum_{i\in C_k}\Vert\mathbf{x}_i-\mathbf{c}\Vert^2=-2\sum_{i\in C_k}(\mathbf{x}_i-\mathbf{c})$'),
           ('t', 'Zero at $\\mathbf{c}=\\bar{\\mathbf{x}}_k$; the sum is a convex quadratic, so this is its minimum.')],
 'bExp': [('h', 'Expanding the square'),
          ('m', r'$\Vert\mathbf{z}-\bar{\mathbf{x}}_k\Vert^2=(\mathbf{z}-\bar{\mathbf{x}}_k)^{\mathsf{T}}(\mathbf{z}-\bar{\mathbf{x}}_k)$'),
          ('m', r'$=\mathbf{z}^{\mathsf{T}}\mathbf{z}-2\bar{\mathbf{x}}_k^{\mathsf{T}}\mathbf{z}+\bar{\mathbf{x}}_k^{\mathsf{T}}\bar{\mathbf{x}}_k$'),
          ('t', 'The term $\\mathbf{z}^{\\mathsf{T}}\\mathbf{z}$ is the same for every class and drops out of the comparison.')],
 'bLDA': [('h', 'From LDA to centroids'),
          ('t', 'With $\\Sigma^{-1}=I/\\sigma^2$ the two quadratic forms become'),
          ('m', r'$\bar{\mathbf{x}}_k^{\mathsf{T}}\mathbf{z}/\sigma^2, \quad \Vert\bar{\mathbf{x}}_k\Vert^2/\sigma^2$'),
          ('t', 'and $\\ln\\pi_k=-\\ln K$ is common to all classes. A positive factor $1/\\sigma^2$ does not change the largest score.')],
 'bMed': [('h', 'The median is central'),
          ('t', 'By Eq. 2.2-2, a subgradient of $\\Sigma_i|x_{ij}-c|$ at $c$ is'),
          ('m', r'$n_{<}(c)-n_{>}(c)+[-n_=,\,n_=]$'),
          ('t', 'with $n_<$, $n_>$, $n_=$ the numbers of values below, above and at $c$. It contains 0 when at most half lie on either side: at the median.')],
 'bSE': [('h', 'A standard error'),
         ('t', 'Let $\\bar x_{-k}$ be the mean of the other $n-n_k$ values. Then'),
         ('m', r'$\bar x_j=[n_k\bar x_{kj}+(n-n_k)\bar x_{-k}]/n$'),
         ('m', r'$\bar x_{kj}-\bar x_j=\frac{n-n_k}{n}(\bar x_{kj}-\bar x_{-k})$'),
         ('t', 'For independent values of variance $\\sigma^2$:'),
         ('m', r'$\mathrm{var}=\frac{(n-n_k)^2}{n^2}\,\sigma^2\left(\frac{1}{n_k}+\frac{1}{n-n_k}\right)$'),
         ('m', r'$=\sigma^2\left(\frac{1}{n_k}-\frac{1}{n}\right)=m_k^2\sigma^2$')],
 'bDrop': [('h', 'A feature drops out'),
           ('t', 'If $d^{\\prime}_{kj}=0$ for every $k$, then $\\bar x^{\\prime}_{kj}=\\bar x_j$ for every class, and'),
           ('m', r"$(z_j-\bar x^{\prime}_{kj})^2=(z_j-\bar x_j)^2$"),
           ('t', 'adds the same amount to every distance: feature $j$ no longer affects the decision.')],
 'bBall': [('h', 'Counting neighbors'),
           ('t', 'If the density $f$ is nearly constant over the ball, the probability that one point falls into it is $f(\\mathbf{z})$ times the ball volume $V_p r^p$, with'),
           ('m', r'$V_1=2,\quad V_2=\pi,\quad V_3=4\pi/3$'),
           ('t', 'Halving $r$ in $p=10$ dimensions divides the count by $2^{10}=1024$.')],
 'bEx1': [('h', 'Pooled spread'),
          ('t', 'Each class has two points at $\\pm 0.5$ from its mean in $x_1$ and $\\pm 1$ in $x_2$:'),
          ('m', r'$\Sigma(x_{i1}-\bar x_{k1})^2=6(0.25)=1.5$'),
          ('m', r'$\Sigma(x_{i2}-\bar x_{k2})^2=6(1)=6$'),
          ('t', 'with $n-K=3$ degrees of freedom; $s_0$ is the median of two values, their mean.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
