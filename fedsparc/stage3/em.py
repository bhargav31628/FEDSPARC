"""Farm-side EM over (class, group) with held-shrinkage trust and an estimated concentration kappa (finding: fixed kappa breaks at d=256)."""
import numpy as np
from scipy.special import logsumexp

def em(z, P, avail, beta=20.0, iters=40, pi0=None, est_kappa=True, kappa=6.0):
    """z (n,d) unit embeddings; P (K,C,d) group prototypes; avail (K,C). Returns pi (C,) class shares, a (C,K) group trust, kappa."""
    K, C, d = P.shape; n = len(z); cos = (z @ P.reshape(K * C, d).T).reshape(n, K, C); kap = kappa
    logS = np.where(avail[None], kap * cos, -np.inf); have = avail.any(0)
    pi = (np.asarray(pi0, float) * have if pi0 is not None else have.astype(float)); pi = pi / pi.sum()
    abar = np.full(K, 1 / K); a = np.where(avail.T, 1.0, 0.0); a /= a.sum(1, keepdims=True) + 1e-12
    for _ in range(iters):
        lw = logS + np.log(pi + 1e-300)[None, None] + np.log(a.T + 1e-300)[None]; lw -= lw.max((1, 2), keepdims=True)
        g = np.exp(lw); g /= g.sum((1, 2), keepdims=True)
        if est_kappa:                                          # Banerjee approximation for the vMF concentration
            R = float((g * np.where(avail[None], cos, 0.0)).sum() / n); R = min(max(R, 1e-3), 0.995)
            kap = float(np.clip(R * (d - R ** 2) / (1 - R ** 2), 1.0, 400.0)); logS = np.where(avail[None], kap * cos, -np.inf)
        Nck = g.sum(0).T; Nc = Nck.sum(1); pi = Nc / n; abar = Nck.sum(0) / n; abar /= abar.sum()
        ab = np.where(avail.T, abar[None], 0.0); ab /= ab.sum(1, keepdims=True) + 1e-12            # shrink toward class-agnostic trust
        a = (Nck + beta * ab) / (Nc[:, None] + beta); a = np.where(avail.T, a, 0.0); a /= a.sum(1, keepdims=True) + 1e-12
    return pi, a, kap

def _scores(z, P, avail, pi, a, kap):
    K, C, d = P.shape; s = np.where(avail[None], kap * (z @ P.reshape(K * C, d).T).reshape(len(z), K, C), -np.inf)
    return s + np.log(a.T + 1e-300)[None] + np.log(pi + 1e-300)[None, None]

def predict(z, P, avail, pi, a, kap):
    """y_hat = argmax_c [ log pi_c + log sum_m a_cm exp(kappa z.p_cm) ]; classes with no packet have pi=0 and are never predicted."""
    return np.argmax(logsumexp(_scores(z, P, avail, pi, a, kap), axis=1), axis=1)

def posterior(z, P, avail, pi, a, kap):
    ls = logsumexp(_scores(z, P, avail, pi, a, kap), axis=1); ls -= ls.max(1, keepdims=True); p = np.exp(ls); return p / p.sum(1, keepdims=True)

def mix_ll(z, P, avail, pi, a, kap): return logsumexp(_scores(z, P, avail, pi, a, kap), axis=(1, 2))

def select_beta(z, P, avail, grid=(0.0, 5.0, 20.0, 80.0, 320.0), iters=25):
    """Held-out-likelihood choice of the shrinkage strength beta (label-free)."""
    h = len(z) // 2; best = (-1e18, 20.0)
    for b in grid:
        pi, a, kp = em(z[:h], P, avail, b, iters); ll = mix_ll(z[h:], P, avail, pi, a, kp).mean()
        if ll > best[0]: best = (ll, b)
    return best[1]
