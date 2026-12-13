import numpy as np


def posterior(X, y, m0, S0, sigma2):
    """
    Batch posterior for  y = Xw + eps,  eps ~ N(0, sigma2 I),  w ~ N(m0, S0).
    X: (N, d), y: (N,), m0: (d,), S0: (d, d). Returns (mN, SN).
    """
    X, y, m0, S0 = map(np.asarray, (X, y, m0, S0))
    S0_inv = np.linalg.inv(S0)
    SN_inv = S0_inv + X.T @ X / sigma2                      # precision update
    SN = np.linalg.inv(SN_inv)
    SN = 0.5 * (SN + SN.T)                                  # enforce symmetry
    mN = SN @ (S0_inv @ m0 + X.T @ y / sigma2)
    return mN, SN


def sequential_posterior(X, y, m0, S0, sigma2):
    """
    Process observations one at a time (rank-1 / Kalman-style update).
    Returns (mN, SN, means), where means has shape (N, d): the posterior
    mean after each observation.
    """
    X, y = np.asarray(X), np.asarray(y)
    m, S = np.asarray(m0, dtype=float).copy(), np.asarray(S0, dtype=float).copy()
    means = np.empty((X.shape[0], m.shape[0]))
    for n, (x, yn) in enumerate(zip(X, y)):
        Sx = S @ x
        s = sigma2 + x @ Sx                                 # predictive variance of y_n (scalar)
        k = Sx / s                                          # gain vector
        m = m + k * (yn - x @ m)                            # innovation correction
        S = S - np.outer(k, Sx)                             # Sherman-Morrison downdate
        S = 0.5 * (S + S.T)
        means[n] = m
    return m, S, means


def predictive(X_test, mN, SN, sigma2):
    """
    Posterior predictive y* | x*, D ~ N(x*^T mN, sigma2 + x*^T SN x*).
    Returns (mean, var), each of shape (N_test,).
    """
    X_test = np.asarray(X_test)
    mean = X_test @ mN
    var = sigma2 + np.einsum("ij,jk,ik->i", X_test, SN, X_test)
    return mean, var