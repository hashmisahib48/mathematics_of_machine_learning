"""One round of messages (Eqs. 7.2-8 to 7.2-10), exemplars (7.2-11)."""
import numpy as np


def update(S, R, A, lam):
    n = len(S); ind = np.arange(n)
    AS = A + S
    k1 = AS.argmax(1); top = AS[ind, k1]     # best and runner-up
    AS[ind, k1] = -np.inf; second = AS.max(1)
    Rn = S - top[:, None]                    # Eq. 7.2-8
    Rn[ind, k1] = S[ind, k1] - second
    R = lam * R + (1 - lam) * Rn             # Eq. 7.2-10
    Rp = np.maximum(R, 0)
    Rp[ind, ind] = R[ind, ind]               # r(k,k) kept as it is
    col = Rp.sum(0)
    An = np.minimum(col - Rp, 0)             # Eq. 7.2-9, i != k
    An[ind, ind] = col - Rp[ind, ind]        # Eq. 7.2-9, a(k,k)
    A = lam * A + (1 - lam) * An
    return R, A


def exemplars(S, is_ex):
    I = np.flatnonzero(is_ex)
    c = S[:, I].argmax(1); c[I] = np.arange(len(I))
    for k in range(len(I)):                  # best member of each
        m = np.flatnonzero(c == k)
        I[k] = m[S[np.ix_(m, m)].sum(0).argmax()]
    c = S[:, I].argmax(1); c[I] = np.arange(len(I))
    centers = np.unique(I[c])
    return centers, np.searchsorted(centers, I[c])
