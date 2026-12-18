"""The slates in the sidebar of Chapter 3: the small steps of the derivations."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
xt = r'\tilde{\mathbf{x}}'; T = r'^{\mathsf{T}}'; v = r'\mathbf{v}'
B = {
 'bVar': [('h', 'Variance of a projection'),
          ('t', 'The centered rows add to zero, so the scores do too:'),
          ('m', r'$\sum_i z_i=' + v + T + r'\sum_i' + xt + r'_i=0$'),
          ('t', 'Each $z_i^2$ is a quadratic form:'),
          ('m', r'$z_i^2=(' + v + T + xt + r'_i)(' + xt + r'_i' + T + v + r')=' + v + T + r'(' + xt + r'_i' + xt + r'_i' + T + r')' + v + r'$'),
          ('t', 'Sum over $i$, divide by $n-1$ and take $\\mathbf{v}$ out of the sum: Eq. 3.2-1 gives $\\mathbf{v}^{\\mathsf{T}}S\\mathbf{v}$.')],
 'bNext': [('h', 'The second component'),
           ('t', 'Add the constraint $\\mathbf{v}^{\\mathsf{T}}\\mathbf{v}_1=0$ with a multiplier $\\phi$:'),
           ('m', r'$2S' + v + r'-2\lambda' + v + r'-\phi\,' + v + r'_1=\mathbf{0}$'),
           ('t', 'Multiply by $\\mathbf{v}_1^{\\mathsf{T}}$. Since $\\mathbf{v}_1^{\\mathsf{T}}S\\mathbf{v}=(S\\mathbf{v}_1)^{\\mathsf{T}}\\mathbf{v}=\\lambda_1\\mathbf{v}_1^{\\mathsf{T}}\\mathbf{v}=0$, the first two terms vanish and $\\phi=0$. So $S\\mathbf{v}=\\lambda\\mathbf{v}$ again, and the largest remaining eigenvalue wins.')],
 'bPyth': [('h', 'Pythagoras'),
           ('t', 'Put $\\mathbf{p}=V_kV_k^{\\mathsf{T}}\\tilde{\\mathbf{x}}$. The residual is orthogonal to the columns of $V_k$:'),
           ('m', r'$V_k' + T + r'(' + xt + r'-\mathbf{p})=V_k' + T + xt + r'-V_k' + T + xt + r'=\mathbf{0}$'),
           ('t', 'so $\\|\\tilde{\\mathbf{x}}\\|^2=\\|\\mathbf{p}\\|^2+\\|\\tilde{\\mathbf{x}}-\\mathbf{p}\\|^2$ and $\\|\\mathbf{p}\\|^2=\\|V_k^{\\mathsf{T}}\\tilde{\\mathbf{x}}\\|^2$. Summed over $i$, the two sums are $(n-1)\\,\\mathrm{tr}\\,S$ and $(n-1)(\\lambda_1+\\cdots+\\lambda_k)$.')],
 'bSVD': [('h', 'From the SVD to S'),
          ('t', 'With $U^{\\mathsf{T}}U=I$ (§2.1):'),
          ('m', r'$\tilde{X}' + T + r'\tilde{X}=VDU' + T + r'UDV' + T + r'=VD^2V' + T + r'$'),
          ('t', 'Divide by $n-1$ and compare with Eq. 3.2-4. Then $\\tilde{X}V=UDV^{\\mathsf{T}}V=UD$.')],
 'bMerge': [('h', 'Merging two batches'),
            ('t', 'Write $\\mathbf{x}_i-\\bar{\\mathbf{x}}=(\\mathbf{x}_i-\\bar{\\mathbf{x}}_a)+(\\bar{\\mathbf{x}}_a-\\bar{\\mathbf{x}})$ for batch $a$. The cross terms sum to zero, so batch $a$ adds $C_a+n_a\\mathbf{e}_a\\mathbf{e}_a^{\\mathsf{T}}$ with'),
            ('m', r'$\mathbf{e}_a=\bar{\mathbf{x}}_a-\bar{\mathbf{x}}=\dfrac{n_b}{n}(\bar{\mathbf{x}}_a-\bar{\mathbf{x}}_b)$'),
            ('t', 'and batch $b$ likewise, with $\\mathbf{e}_b=-(n_a/n)(\\bar{\\mathbf{x}}_a-\\bar{\\mathbf{x}}_b)$. Finally'),
            ('m', r'$n_a\dfrac{n_b^2}{n^2}+n_b\dfrac{n_a^2}{n^2}=\dfrac{n_an_b(n_a+n_b)}{n^2}=\dfrac{n_an_b}{n}$')],
 'bQuad': [('h', 'Eigenvalues of a 2 × 2 matrix'),
           ('t', 'For $S=(a,\\ b;\\ b,\\ c)$, $|S-\\lambda I|=0$ reads'),
           ('m', r'$\lambda^2-(a+c)\lambda+(ac-b^2)=0$'),
           ('t', 'The second row of $(S-\\lambda I)\\mathbf{v}=\\mathbf{0}$, $bv_1+(c-\\lambda)v_2=0$, is solved by $\\mathbf{v}\\propto(\\lambda-c,\\ b)$; the first row then holds too.')],
}
if __name__ == '__main__':
    for k, val in B.items():
        hang('H3', val, os.path.join(HERE, 'png', k + '.png')); print(k)
