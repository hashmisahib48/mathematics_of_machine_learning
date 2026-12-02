# Softmax, cross-entropy and gradient of softmax regression.
import numpy as np


def softmax(T):
    """Probabilities from the scores T (n x K), row by row."""
    E = np.exp(T - T.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def loss_grad(W, b, X, Y, lam):
    """Penalized cross-entropy J and its gradient, summed over i."""
    T = X @ W.T + b                          # scores t_ik
    c = T.max(axis=1, keepdims=True)
    lse = c[:, 0] + np.log(np.exp(T - c).sum(axis=1))
    J = np.sum(lse - (Y * T).sum(axis=1)) + lam / 2 * np.sum(W**2)
    E = np.exp(T - lse[:, None]) - Y         # p_ik - y_ik
    return J, E.T @ X + lam * W, E.sum(axis=0)

