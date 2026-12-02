"""The slates in the sidebar of Chapter 5."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
xt = r'\tilde{\mathbf{x}}'
B = {
 'b1': [('h', 'The score after an update'),
        ('t', 'Replace $\\tilde{\\mathbf{w}}$ by $\\tilde{\\mathbf{w}}+\\eta y_i' + xt + '_i$:'),
        ('m', r'$t_i^{\mathrm{new}}=(\tilde{\mathbf{w}}+\eta y_i' + xt + r'_i)^{\mathsf{T}}' + xt + r'_i$'),
        ('m', r'$=t_i+\eta\,y_i\,\Vert' + xt + r'_i\Vert^2$'),
        ('t', 'Multiply by $y_i$ and use $y_i^2=1$; this gives Eq. 5.2-5.')],
 'b2': [('h', 'Why η does not matter'),
        ('t', 'From $\\tilde{\\mathbf{w}}=\\mathbf{0}$, every update adds $\\eta y_i' + xt + '_i$, so after any sequence of updates'),
        ('m', r'$\tilde{\mathbf{w}}=\eta\sum_{\mathrm{mistakes}}y_i' + xt + r'_i$'),
        ('t', 'Every score is $\\eta$ times the score for $\\eta=1$. Its sign, hence every decision and every later update, is the same.')],
 'b3': [('h', 'Distance to the boundary'),
        ('t', 'Move from $\\mathbf{x}$ along the normal to the point $\\mathbf{x}-s\\,\\mathbf{w}/\\Vert\\mathbf{w}\\Vert$ on the boundary:'),
        ('m', r'$\mathbf{w}^{\mathsf{T}}\mathbf{x}+b-s\Vert\mathbf{w}\Vert=0$'),
        ('m', r'$s=(\mathbf{w}^{\mathsf{T}}\mathbf{x}+b)/\Vert\mathbf{w}\Vert$'),
        ('t', 'The distance is $|s|$, Eq. 5.2-7.')],
 'b4': [('h', 'Unrolling the two steps'),
        ('t', 'Add the inequalities of the updates 1 to $k$, with $\\tilde{\\mathbf{w}}_0=\\mathbf{0}$:'),
        ('m', r'$\mathbf{u}^{\mathsf{T}}\tilde{\mathbf{w}}_k\geq 0+\gamma+\cdots+\gamma=k\gamma$'),
        ('m', r'$\Vert\tilde{\mathbf{w}}_k\Vert^2\leq 0+R^2+\cdots+R^2=kR^2$'),
        ('t', 'Updates happen only at mistakes, so $k$ counts the mistakes.')],
 'b5': [('h', 'Cauchy–Schwarz'),
        ('t', 'For two vectors at the angle $\\theta$,'),
        ('m', r'$\mathbf{u}^{\mathsf{T}}\mathbf{v}=\Vert\mathbf{u}\Vert\Vert\mathbf{v}\Vert\cos\theta\leq\Vert\mathbf{u}\Vert\Vert\mathbf{v}\Vert$'),
        ('t', 'Square $k\\gamma\\leq\\sqrt{k}R$ and divide by $k\\gamma^2$: $k\\leq R^2/\\gamma^2$.')],
 'b6': [('h', 'The largest margin'),
        ('t', 'Write $\\mathbf{u}=\\mathbf{v}/\\Vert\\mathbf{v}\\Vert$, with $\\mathbf{v}$ scaled so that $\\min_i y_i\\mathbf{v}^{\\mathsf{T}}' + xt + '_i=1$. Then'),
        ('m', r'$\gamma=\min_i y_i\mathbf{u}^{\mathsf{T}}' + xt + r'_i=1/\Vert\mathbf{v}\Vert$'),
        ('t', 'so the largest $\\gamma$ belongs to the shortest $\\mathbf{v}$ that meets every constraint.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
