"""Every number of Sections 6.1, 6.2 and 6.4 (hand calculations)."""
import warnings, numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import SGDClassifier
warnings.simplefilter('ignore')
X = np.array([[1, 2], [2, 0], [-1, 1], [0, -2.]]); y = np.array([1, 1, -1, -1])
print('== 6.1 exact minimizers, alpha = 0.1')
L = {'hinge': lambda m: np.maximum(0, 1 - m), 'log_loss': lambda m: np.logaddexp(0, -m),
     'modified_huber': lambda m: np.where(m >= -1, np.maximum(0, 1 - m) ** 2, -4 * m),
     'squared_hinge': lambda m: np.maximum(0, 1 - m) ** 2, 'perceptron': lambda m: np.maximum(0, -m)}
a = 0.1; xn = np.array([1.0, 0.0])
for k, f in L.items():
    E = lambda v: f(y * (X @ v[:2] + v[2])).mean() + a / 2 * v[:2] @ v[:2]
    best = None
    for s in [np.zeros(3), np.array([1, .5, -.5])]:
        r = minimize(E, s, method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=40000))
        r = minimize(E, r.x, method='Powell', options=dict(xtol=1e-12, ftol=1e-14))
        if best is None or r.fun < best.fun: best = r
    v = best.x; sc = xn @ v[:2] + v[2]
    print(f'{k:15s} w = {v[:2].round(4)} b = {v[2]:.4f} E = {best.fun:.4f} margins {np.round(y*(X@v[:2]+v[2]),3)} score(1,0) = {sc:.4f}')
    if k == 'log_loss': print('   P(+1 | (1,0)) =', round(1 / (1 + np.exp(-sc)), 4))
    if k == 'modified_huber': print('   P(+1 | (1,0)) =', round((np.clip(sc, -1, 1) + 1) / 2, 4))
v = np.array([0.8, 0.4, -0.6]); print('hinge candidate (0.8,0.4,-0.6): E =', L['hinge'](y*(X@v[:2]+v[2])).mean() + a/2*v[:2]@v[:2], 'margins', y*(X@v[:2]+v[2]))
# KKT multipliers: alpha*w = (1/n) sum beta_i y_i x_i, sum beta_i y_i = 0
A = np.vstack([(y[:3, None] * X[:3]).T / 4, y[:3]]); rhs = np.r_[a * v[:2], 0]
print('   beta (pts 1-3):', np.linalg.lstsq(A, rhs, rcond=None)[0].round(4))
print('== 6.2 optimal schedule')
for al in [0.2, 1e-4, 0.01]:
    e1 = al ** -0.25; t0 = al ** -0.75
    print(f'alpha={al}: eta1 = {e1:.4f}, t0 = {t0:.4f}, eta_2..4 =', [round(1/(al*(t0+t-1)), 4) for t in (2, 3, 4)], 'eta_1e6 =', f'{1/(al*(t0+1e6-1)):.3e}')
    c = SGDClassifier(alpha=al, shuffle=False, max_iter=1, tol=None).fit(X[[0, 2]], y[[0, 2]])
    # after the first update w = eta1*y1*x1 (w starts at 0); the second update scales and adds
    c1 = SGDClassifier(alpha=al, shuffle=False, max_iter=1, tol=None, penalty=None).fit(X[[0, 2]], y[[0, 2]])
    print('   sklearn (no penalty, 2 points): w =', c1.coef_[0].round(4), ' check eta1*x1+eta2*(-1)(-1,1)?', (e1*X[0] + 1/(al*(t0+1))*np.array([1, -1])).round(4))
print('== 6.4-1 one epoch, hinge, alpha = 0.2, eta = 0.5')
w = np.zeros(2); b = 0.0; eta, al = 0.5, 0.2
for i, (xi, yi) in enumerate(zip(X, y), 1):
    m = yi * (w @ xi + b); g = -1.0 if m <= 1 else 0.0
    w = (1 - eta * al) * w - eta * g * yi * xi; b -= eta * g * yi
    print(f'step {i}: m = {m:.4f}, L\' = {g:.0f}, w = {w.round(4)}, b = {b:.4f}')
print('   training margins:', (y * (X @ w + b)).round(4), ' E =', round(np.maximum(0, 1 - y*(X@w+b)).mean() + al/2*w@w, 4))
print('   initial E =', 1.0)
print('== 6.4-1(b) optimal rates for alpha = 0.2, one epoch with sklearn')
c = SGDClassifier(alpha=0.2, shuffle=False, max_iter=1, tol=None).fit(X, y); print('   sklearn w, b =', c.coef_[0].round(4), c.intercept_.round(4))
w = np.zeros(2); b = 0.0; t0 = 0.2 ** -0.75
for t, (xi, yi) in enumerate(zip(X, y), 1):
    eta = 1 / (0.2 * (t0 + t - 1)); m = yi * (w @ xi + b); g = -1.0 if m <= 1 else 0.0
    w = max(0, 1 - eta * 0.2) * w - eta * g * yi * xi; b -= eta * g * yi
    print(f'   t={t}: eta = {eta:.4f}, decay = {1-eta*0.2:.4f}, m = {m:.4f}, w = {w.round(4)}, b = {b:.4f}')
print('== 6.4-2 PA-I and PA-II, C = 0.4, no intercept')
for kind in ['pa1', 'pa2']:
    w = np.zeros(2); C = 0.4
    for i, (xi, yi) in enumerate(zip(X, y), 1):
        m = yi * w @ xi; l = max(0, 1 - m); q = xi @ xi
        tau = min(C, l / q) if kind == 'pa1' else l / (q + 1 / (2 * C))
        w = w + tau * yi * xi
        print(f'{kind} step {i}: m = {m:.4f}, loss = {l:.4f}, |x|^2 = {q:.0f}, l/|x|^2 = {l/q:.4f}, tau = {tau:.4f}, w = {w.round(4)}')
    print('   new margins', (y * (X @ w)).round(4), ' margin of point 4 after its step:', round(y[3] * X[3] @ w, 4))
    c = SGDClassifier(learning_rate=kind, eta0=C, penalty=None, fit_intercept=False, shuffle=False, max_iter=1, tol=None).fit(X, y)
    print('   sklearn', c.coef_[0].round(4))
print('== modified huber probabilities of the 6.4-1 epoch weights at (1,0)')
w = np.array([0.8145, 1.279]); b = -0.5; f = w @ xn + b
print('   f =', round(f, 4), ' p =', round((np.clip(f, -1, 1) + 1) / 2, 4))
