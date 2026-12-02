"""Hand numbers of Examples 7.4-1 and 7.4-2, recomputed from the rounded values printed in the text."""
import numpy as np
x = np.array([1.4, 1.4, 4.7, 4.5, 6.0, 5.1]); y = np.array([0, 0, 1, 1, 2, 2]); Y = np.eye(3)[y]
print('sum x', x.sum(), 'class sums', [round(x[y == k].sum(), 4) for k in range(3)])
g = (x.sum() / 3 - np.array([2.8, 9.2, 11.1])) / 6; print('grad/n', g.round(4))
w1 = -0.2 * g.round(4); print('w after step', w1.round(4))
t = 1.4 * w1.round(4); e = np.exp(t); print('t1', t.round(4), 'p1', (e / e.sum()).round(4))
w = np.array([-0.9402, 0.1422, 0.7980]); b = np.array([3.3568, -0.0719, -3.2849])
print('sums', w.sum().round(6), b.sum().round(6))
p1 = np.array([0.8602, 0.8602, 0.0921, 0.1179, 0.0150, 0.0545]); print('sum p_i1', p1.sum().round(4))
print('sum (y-p)x', round(2 * 0.1398 * 1.4 - 0.0921 * 4.7 - 0.1179 * 4.5 - 0.0150 * 6.0 - 0.0545 * 5.1, 4))
t = 4.0 * w + b; e = np.exp(t); print('t', t.round(4), 'e', e.round(4), 'sum', e.sum().round(4), 'p', (e / e.sum()).round(4))
print('b12', ((b[0] - b[1]) / (w[1] - w[0])).round(4), 'b23', ((b[1] - b[2]) / (w[2] - w[1])).round(4))
