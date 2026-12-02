"""The slates in the sidebar of Chapter 7: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'bK2': [('h', 'Two classes'),
         ('t', 'Divide numerator and denominator of $p_2$ by $e^{t_2}$:'),
         ('m', r'$p_2=\frac{1}{1+e^{-(t_2-t_1)}}=\sigma(t_2-t_1)$'),
         ('t', 'With $y_{i2}=y_i$ and $y_{i1}=1-y_i$, Eq. 7.2-7 becomes $n$ times the cost of Level A, Eq. 7.2-5, for the score $t_2-t_1$.')],
 'bChain': [('h', 'Chain rule, one flower'),
            ('t', 'By Eq. 2.4-6 for observation $i$:'),
            ('m', r'$\partial J_i/\partial t_{il}=p_{il}-y_{il}$'),
            ('t', 'Only score $k$ contains row $k$ of $W$:'),
            ('m', r'$\partial t_{il}/\partial w_{kj}=\delta_{kl}\,x_{ij}$'),
            ('m', r'$\partial t_{il}/\partial b_k=\delta_{kl}$'),
            ('t', 'So the sum over $l$ keeps only $l=k$.')],
 'bHess': [('h', 'Second derivative'),
           ('t', 'Differentiate $(p_{ik}-y_{ik})x_{ij}$; $y_{ik}$ is fixed. By Eq. 2.4-5 and the chain rule,'),
           ('m', r'$\frac{\partial p_{ik}}{\partial w_{lm}}=\sum_q\frac{\partial p_{ik}}{\partial t_{iq}}\,\delta_{ql}x_{im}$'),
           ('m', r'$=p_{ik}(\delta_{kl}-p_{il})\,x_{im}$')],
 'bVar': [('h', 'A variance'),
          ("t", r'Multiply Eq. 7.2-10 by $v_{kj}v_{lm}$ and sum over $j$, $m$, $k$, $l$. Since $\Sigma_j v_{kj}x_{ij}=s_{ik}$,'),
          ('m', r'$\sum_{k,l}p_{ik}(\delta_{kl}-p_{il})s_{ik}s_{il}$'),
          ('m', r'$=\sum_k p_{ik}s_{ik}^2-\left(\sum_k p_{ik}s_{ik}\right)^2$'),
          ('t', 'This is the variance of the values $s_{ik}$ drawn with probabilities $p_{ik}$: never negative, and zero only when all $s_{ik}$ are equal.')],
 'bShift': [('h', 'The best shift'),
            ('t', 'Shift every row by $\\mathbf{c}$; only the penalty changes:'),
            ('m', r'$f(\mathbf{c})=\frac{\lambda}{2}\sum_k\|\mathbf{w}_k+\mathbf{c}\|^2$'),
            ('m', r'$\nabla f=\lambda\sum_k(\mathbf{w}_k+\mathbf{c})=\mathbf{0}$'),
            ('t', 'gives $\\mathbf{c}=-\\Sigma_k\\mathbf{w}_k/K$: the penalty prefers rows with mean zero.')],
 'bInt': [('h', 'Intercepts'),
          ('t', 'Probabilities and one-hot labels both add to 1 in each row:'),
          ('m', r'$\sum_k\frac{\partial J}{\partial b_k}=\sum_i\sum_k(p_{ik}-y_{ik})=0$'),
          ('t', 'A gradient step from $\\mathbf{b}=\\mathbf{0}$ therefore keeps $\\Sigma_k b_k=0$.')],
 'bStep': [('h', 'Step size'),
           ('t', 'Near the minimum, gradient descent converges when'),
           ('m', r'$0<\eta<2/L$'),
           ('t', 'with $L$ the largest eigenvalue of the Hessian of $J_\\lambda/n$ there. For the six flowers $L=8.29$, so $\\eta<0.24$.')],
 'bEx1': [('h', 'Why setosa drops'),
          ('t', 'All petal lengths are positive and the intercepts stay at zero, so the step lowers the setosa score of every flower. Centered features avoid this lopsided start.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
