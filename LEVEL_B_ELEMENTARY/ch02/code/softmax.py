# Softmax, log-sum-exp and the max-subtraction trick
import numpy as np
from scipy.special import logsumexp, softmax

def log_sum_exp(z):
    c = z.max()                                # Eq. 2.4-4
    return c + np.log(np.exp(z - c).sum())

def soft_max(z):
    return np.exp(z - log_sum_exp(z))          # Eq. 2.4-3

z = np.array([2.0, 1.0, -1.0])
p = soft_max(z)
print("p =", p.round(4), " sum =", p.sum().round(12))
lse = log_sum_exp(z)
print("LSE =", lse.round(4), " scipy:", logsumexp(z).round(4))

big = z + 1000.0
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(big) / np.exp(big).sum()
print("naive:", naive)
print("trick:", soft_max(big).round(4), "scipy:", softmax(big).round(4))

y = 1                                          # true class: the second
loss = lse - z[y]                              # Eq. 2.4-6
grad = p - np.eye(3)[y]
print("loss =", loss.round(4), " gradient =", grad.round(4))
h = 1e-6                                       # check Eq. 2.4-5
num = [(log_sum_exp(z + h * e) - log_sum_exp(z - h * e)) / (2 * h)
       for e in np.eye(3)]
print("finite-difference dLSE/dz =", np.round(num, 4))
