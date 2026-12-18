import numpy as np
from scipy.special import logsumexp
from sklearn.datasets import load_digits
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import StratifiedKFold
X,y=load_digits(return_X_y=True)
cv=StratifiedKFold(10,shuffle=True,random_state=0)
def run(h,mode):
    acc=[]
    for tr,te in cv.split(X,y):
        S=[]
        for c in range(10):
            A=X[tr][y[tr]==c]; pri=np.log(len(A)/len(tr))
            if mode=='exact':
                D2=((X[te][:,None,:]-A[None])**2).sum(2)
                s=logsumexp(-D2/(2*h*h),1)-np.log(len(A))-32*np.log(2*np.pi*h*h)
            else:
                s=KernelDensity(bandwidth=h,**mode).fit(A).score_samples(X[te])
            S.append(s+pri)
        acc.append(np.mean(np.argmax(S,0)==y[te]))
    return np.mean(acc)
for h in [1,2,3,4,6,8]:
    print(h, 'exact %.4f'%run(h,'exact'), 'sk default %.4f'%run(h,{}), 'sk leaf 2000 %.4f'%run(h,dict(leaf_size=2000)), 'sk depth %.4f'%run(h,dict(breadth_first=False)), 'ball %.4f'%run(h,dict(algorithm='ball_tree')))
