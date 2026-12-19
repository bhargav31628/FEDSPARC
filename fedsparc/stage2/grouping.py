"""Contributor grouping by masked prototype-agreement distance, with outlier quarantine (finding: independent bad labs hijack clusters)."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def agreement_dist(S, n):
    N, C, d = S.shape; has = n > 0; P = unit(S.astype(np.float64) + 1e-12); num = np.zeros((N, N)); cnt = np.zeros((N, N))
    for c in range(C):
        idx = np.where(has[:, c])[0]
        if len(idx) < 2: continue
        Pc = P[idx, c]; num[np.ix_(idx, idx)] += Pc @ Pc.T; cnt[np.ix_(idx, idx)] += 1
    D = np.where(cnt > 0, 1 - num / np.maximum(cnt, 1), 1.0); D = (D + D.T) / 2; np.fill_diagonal(D, 0); return D

def group(S, n, M, k=3, zt=4.0):
    """<= M groups plus one extra 'quarantine' group for robust outliers (k-NN distance more than zt MADs above the median)."""
    N = len(S)
    if N <= M: return np.arange(N)
    D = agreement_dist(S, n); lab = np.zeros(N, int); q = np.zeros(N, bool)
    if N > max(M + 2, 10):
        r = np.sort(D + np.eye(N) * 9, 1)[:, :k].mean(1); med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med)) + 1e-9; q = (r - med) / mad > zt
    keep = np.where(~q)[0]
    if len(keep) > M: lab[keep] = fcluster(linkage(squareform(D[np.ix_(keep, keep)], checks=False), "average"), M, "maxclust") - 1
    else: lab[keep] = np.arange(len(keep))
    if q.any(): lab[q] = lab.max() + 1
    return lab

def pool(S, n, lab):
    """Pooling by addition: group sums -> unit prototypes (K, C, d), availability (K, C), counts (K, C)."""
    K = lab.max() + 1
    Sk = np.stack([S[lab == k].astype(np.float64).sum(0) for k in range(K)]); nk = np.stack([n[lab == k].sum(0) for k in range(K)])
    return unit(Sk + 1e-12), nk > 0, nk

def choose_M(S, n, Z_consumers, cands=(2, 4, 6, 8, 12), tol=0.02):
    """Pick the smallest M whose held-out consumer likelihood is within tol of the best (no labels used)."""
    from ..stage3.em import em, mix_ll
    best = {}
    for M in cands:
        if M >= len(S): continue
        P, av, _ = pool(S, n, group(S, n, M)); ll = []
        for Z in Z_consumers[:3]:
            h = len(Z) // 2; pi, a, kp = em(Z[:h], P, av, 20.0, 25); ll.append(mix_ll(Z[h:], P, av, pi, a, kp).mean())
        best[M] = float(np.mean(ll))
    if not best: return len(S)
    top = max(best.values()); return min(M for M, v in best.items() if v >= top - tol)
