import sys, numpy as np
sys.path.insert(0, '../code')
from sklearn import svm
from dcd import LinearSVC
X6 = np.array([[0,0],[1,0],[1,1],[3,1],[1,3],[3,3]], float); y6 = np.array([-1,-1,-1,1,1,1.])
print('== 8.4-1 hard margin')
s = svm.SVC(kernel='linear', C=1e6, tol=1e-12).fit(X6, y6); a = np.zeros(6); a[s.support_] = np.abs(s.dual_coef_[0])
print('w', s.coef_, 'b', s.intercept_, 'alpha', a, 'm', s.decision_function(X6)*y6, 'width', 2/np.linalg.norm(s.coef_), 'sum a', a.sum(), '||w||^2', (s.coef_**2).sum())
print('dual obj', a.sum() - 0.5*(s.coef_**2).sum(), 'primal', 0.5*(s.coef_**2).sum())
print('== 8.4-2 soft margin C=1')
X8 = np.vstack([X6, [[0,1.5],[0.5,0.5]]]); y8 = np.r_[y6, -1, 1]
s = svm.SVC(kernel='linear', C=1, tol=1e-12).fit(X8, y8); a = np.zeros(8); a[s.support_] = np.abs(s.dual_coef_[0])
w, b = s.coef_[0], s.intercept_[0]; m = (X8@w + b)*y8; xi = np.maximum(0, 1-m)
print('w', w, 'b', b, 'alpha', a, 'm', m, 'xi', xi)
P = 0.5*w@w + xi.sum(); D = a.sum() - 0.5*w@w; print('primal', P, 'dual', D, 'sum xi', xi.sum(), 'train errors', (m<0).sum())
print('w from alpha', (a*y8)@X8, 'sum a y', a@y8)
print('hinge-form 1/n', P/8)
print('== 8.4-3 DCD, penalized intercept, C=1, s=1, visiting order 1..6')
Xt = np.c_[X6, np.ones(6)]; al = np.zeros(6); wt = np.zeros(3)
for ep in range(2):
  for i in range(6):
    G = y6[i]*wt@Xt[i]-1; new = min(max(al[i]-G/(Xt[i]@Xt[i]),0),1); wt += (new-al[i])*y6[i]*Xt[i]; al[i] = new
    print(ep+1, i+1, 'Q', Xt[i]@Xt[i], 'G', round(G,4), 'alpha', round(new,4), 'w~', wt.round(4), wt*11)
for sc in [1, 10, 100]:
    o = LinearSVC(C=1, intercept_scaling=sc, tol=1e-12, max_iter=100000).fit(X6, y6)
    k = svm.LinearSVC(loss='hinge', C=1, intercept_scaling=sc, tol=1e-10, max_iter=1000000).fit(X6, y6)
    print('s', sc, 'own', o.coef_.round(4), o.intercept_.round(4), o.alpha_.round(4), 'sk', k.coef_.round(4), k.intercept_.round(4), 'm', (o.decision_function(X6)*y6).round(4))
o = LinearSVC(C=1, tol=1e-12, max_iter=100000).fit(X6, y6); w = o.coef_[0]; b = o.intercept_[0]
xi = np.maximum(0, 1-(X6@w+b)*y6); print('penalized primal', 0.5*(w@w+b*b)+xi.sum(), 'dual', o.alpha_.sum()-0.5*(w@w+b*b), 'xi', xi)
k = svm.LinearSVC(C=1).fit(X6, y6); print('default squared hinge', k.coef_, k.intercept_)
