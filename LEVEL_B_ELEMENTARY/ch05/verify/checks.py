"""Hand calculations of §5.1-§5.4 recomputed (run from this folder)."""
import numpy as np
X = np.array([[3, 5], [0, 1], [2, 4], [5, 4], [1, 1], [0, 0]], float); y = np.array([1, -1, 1, 1, -1, -1])
w = np.zeros(2); b = 0.0
print('Example 5.4-1 trace: epoch i x y t y*t -> w b')
for ep in range(1, 4):
    for i, (x, s) in enumerate(zip(X, y)):
        t = w @ x + b; mk = s * t <= 0; old = s * t
        if mk: w = w + s * x; b += s
        print(ep, i + 1, x.astype(int), s, t, old, 'UPDATE' if mk else '', w, b, (f'new y*t = {s * (w @ x + b)}' if mk else ''))
Xa = np.c_[X, np.ones(6)]
print('R^2', (Xa ** 2).sum(1), 'max', (Xa ** 2).sum(1).max())
for u in [np.array([0, 2, -5.]), np.array([1, 1, -3.]), np.array([1, 1, -4.])]:
    m = y * (Xa @ u); g = m.min() / np.linalg.norm(u)
    print('u', u, 'margins*norm', m, 'gamma', round(g, 4), 'bound', round(42 / g ** 2, 2))
print('distance of points to x1+x2=3:', np.round(np.abs(X.sum(1) - 3) / np.sqrt(2), 4))
print('Eq 5.2-5 check, update 3: point 5 old t', np.array([3, 4]) @ X[4] + 0, 'new t', np.array([2, 3]) @ X[4] - 1, 'norm2', (Xa[4] ** 2).sum())
print('new student (4,2): t =', 4 + 2 - 3)
# XOR
Xx = np.array([[0, 0], [1, 0], [0, 1], [1, 1.]]); yx = [-1, 1, 1, -1]; w = np.zeros(2); b = 0
for ep in range(2):
    for x, s in zip(Xx, yx):
        t = w @ x + b
        if s * t <= 0: w = w + s * x; b += s
        print('XOR', ep + 1, x, s, t, w, b)
