"""Two-stage harm audit (deck slides 45-47, redesigned per findings 6-8). Stage A: group-relative screen on the server. Stage B: consumers verify by held-out likelihood and vote."""
import numpy as np
from ..stage2.grouping import unit, pool
from .em import em, mix_ll

def screen_scores(S, n, lab):
    """Median robust z of each contributor's agreement with its group's pool WITHOUT it (low = suspicious)."""
    N, C, d = S.shape; Sd = S.astype(np.float64); K = lab.max() + 1
    Sk = np.stack([Sd[lab == k].sum(0) for k in range(K)]); nk = np.stack([n[lab == k].sum(0) for k in range(K)]); ag = np.full((N, C), np.nan)
    for j in range(N):
        rest = Sk[lab[j]] - Sd[j]; rn = nk[lab[j]] - n[j]; ok = (n[j] > 0) & (rn > 0)
        if ok.any(): ag[j, ok] = (unit(Sd[j, ok] + 1e-12) * unit(rest[ok] + 1e-12)).sum(-1)
    z = np.full_like(ag, np.nan)
    for c in range(C):
        ok = np.isfinite(ag[:, c])
        if ok.sum() < 3: continue
        v = ag[ok, c]; med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med)) + 1e-9; z[ok, c] = (v - med) / mad
    return np.array([np.nanmedian(z[j]) if np.isfinite(z[j]).any() else 0.0 for j in range(N)])

def verify(S, n, lab, Zs, cands, zthr=1.0, min_w=0.02, nvote=5, beta=20.0):
    """Leave-one-contributor-out held-out likelihood. Returns the candidates retracted by a usage-weighted majority of consumers."""
    Pw, aw, _ = pool(S, n, lab); out = []
    for j in cands:
        S2, n2 = S.copy(), n.copy(); S2[j] = 0; n2[j] = 0; Po, ao, _ = pool(S2, n2, lab); votes = wsum = 0.0
        for Z in Zs[:nvote]:
            h = len(Z) // 2; piw, a1, kw = em(Z[:h], Pw, aw, beta, 25); pio, a2, ko = em(Z[:h], Po, ao, beta, 25); w = piw[n[j] > 0].sum()
            if w < min_w: continue
            dd = mix_ll(Z[h:], Po, ao, pio, a2, ko) - mix_ll(Z[h:], Pw, aw, piw, a1, kw)
            wsum += w; votes += w * (dd.mean() > zthr * (dd.std() / np.sqrt(len(dd)) + 1e-9))
        if wsum > 0 and votes > 0.5 * wsum: out.append(int(j))
    return out

def candidates(S, n, lab, mode, Q=20, cut=-1.0):
    N = len(S)
    if mode == "HPDA": return list(range(N))                         # few labs: every lab is checked by the consumers
    sc = screen_scores(S, n, lab); c = [int(j) for j in np.argsort(sc)[:Q] if sc[j] < cut]
    q = [int(j) for j in np.where(lab == lab.max())[0]][:30] if (lab == lab.max()).sum() < N / 2 else []     # quarantine group
    return list(dict.fromkeys(c + q))
