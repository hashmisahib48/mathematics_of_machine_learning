"""The slate in the sidebar of Chapter 1 (numbers from verify/problems.txt)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'lib'))
from slate import hang
B = {
 'b1': [('h', 'Combining two batches'),
        ('t', 'Batch 1 holds 2 and 4, batch 2 holds 6, 8 and 10. Their means are 3 and 8. The mean of all five values is'),
        ('m', r'$\dfrac{2\cdot 3+3\cdot 8}{2+3}=\dfrac{30}{5}=6$'),
        ('t', 'the same as (2+4+6+8+10)/5. Each batch adds its count and its sum, and nothing else needs to be kept.')],
}
if __name__ == '__main__':
    for k, v in B.items():
        hang('H3', v, os.path.join(HERE, 'png', k + '.png')); print(k)
