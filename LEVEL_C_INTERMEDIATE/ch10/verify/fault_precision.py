import numpy as np, warnings
from scipy.special import logsumexp
from sklearn.datasets import load_digits
from sklearn.neighbors import KernelDensity
X,y=load_digits(return_X_y=True)
A=X[y==3]; Q=X[y==0]
def exact(Q,A,h):
    D2=((Q[:,None,:]-A[None])**2).sum(2)   # exact integer squared distances
    return logsumexp(-D2/(2*h*h),1)-np.log(len(A))-A.shape[1]/2*np.log(2*np.pi*h*h)
for h in [1,2,3,4,6,8]:
    B=exact(Q,A,h)
    for alg in ['kd_tree','ball_tree']:
        for bf in [True,False]:
            for ls in [1,40,1000]:
                S=KernelDensity(bandwidth=h,algorithm=alg,breadth_first=bf,leaf_size=ls).fit(A).score_samples(Q)
                e=S-B
                print(f"h={h} {alg:9s} bf={bf!s:5s} leaf={ls:4d} max+ {e.max():9.3g} min {e.min():9.3g}")
