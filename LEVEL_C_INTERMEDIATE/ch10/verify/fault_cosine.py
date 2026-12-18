import numpy as np, warnings
from scipy.integrate import quad
from scipy.special import gammaln
from sklearn.neighbors import KernelDensity
from sklearn.neighbors._kd_tree import kernel_norm
for d in range(1,9):
    I=quad(lambda r: np.cos(np.pi*r/2)*r**(d-1),0,1)[0]
    S=np.log(2)+d/2*np.log(np.pi)-gammaln(d/2)
    true=-(S+np.log(I))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk=kernel_norm(1.0,d,'cosine',return_log=True)
    print(d, f"true logc {true:.6f} sk {sk:.6f} ratio sk/true integrates {np.exp(sk-true):.6f}")
# direct: integrate sklearn density in 2-D for single point at origin, h=1
kd=KernelDensity(kernel='cosine',bandwidth=1.0).fit(np.zeros((1,2)))
g=np.linspace(-1,1,801); XX,YY=np.meshgrid(g,g)
p=np.exp(kd.score_samples(np.c_[XX.ravel(),YY.ravel()]))
print("2-D grid integral", p.sum()*(g[1]-g[0])**2)
from scipy.integrate import dblquad
f=lambda y,x: np.exp(kd.score_samples([[x,y]])[0])
print("dblquad", dblquad(f,-1,1,lambda x:-np.sqrt(max(1-x*x,0)),lambda x:np.sqrt(max(1-x*x,0)),epsabs=1e-7)[0])
for d in [3,4,6]:
    kd=KernelDensity(kernel='cosine',bandwidth=1.0).fit(np.zeros((1,d)))
    print(d, kd.score_samples(np.zeros((1,d))+0.1))
