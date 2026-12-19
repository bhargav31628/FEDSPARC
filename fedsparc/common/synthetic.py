"""Synthetic worlds (structured domain shift, long-tail coverage, several corruption types) and the baselines FedSPARC is compared with."""
import numpy as np
from scipy.optimize import nnls
from .anchors import etf_anchors
from ..stage2.grouping import unit, pool
from ..stage3.em import em, predict

DEF = dict(C=38, d=128, N=20, G=3, kappa=6.0, shift=3.0, mis=0.2, a1v=0.2, nf=3, nt=400, ntest=1200, cov=(0.4, 0.9), nsamp=(20, 80),
           bad_frac=0.0, bad_kind="swap", coord=True)

def make_world(cfg, seed):
    cfg = {**DEF, **cfg}; rng = np.random.default_rng(seed); C, d, N, G, kap = cfg["C"], cfg["d"], cfg["N"], cfg["G"], cfg["kappa"]
    A = etf_anchors(C, max(d, C), seed).astype(np.float64)[:, :d] if d >= C else unit(np.linalg.qr(rng.standard_normal((d, C)))[0].T)
    W = rng.standard_normal((G, C, C)) / np.sqrt(C); Pg = unit(A[None] + cfg["shift"] * np.einsum("gck,kd->gcd", W, A))
    gof = np.arange(N) % G; has = np.zeros((N, C), bool); pop = 1.0 / (1 + rng.permutation(C)) ** 0.5; pop /= pop.sum()
    for j in range(N): has[j, rng.choice(C, max(3, int(C * rng.uniform(*cfg["cov"]))), replace=False, p=pop)] = True
    for c in np.where(~has.any(0))[0]: has[rng.integers(0, N), c] = True
    ns = rng.integers(cfg["nsamp"][0], cfg["nsamp"][1] + 1, (N, C)) * has; n = ns.astype(float)
    typ = np.zeros(N, int); nb = int(round(cfg["bad_frac"] * N)); order = rng.permutation(N)[:nb]
    kinds = {"swap": [1], "noise": [2], "sensor": [3], "mixed": [1, 2, 3]}[cfg["bad_kind"]]
    for i, j in enumerate(order): typ[j] = kinds[i % len(kinds)]
    base = np.arange(C); sw = rng.permutation(C)[: C // 2]; base[sw] = np.roll(sw, 1); bias = cfg["mis"] * unit(rng.standard_normal((N, d)))
    S = np.zeros((N, C, d)); 
    for j in range(N):
        cs = np.where(has[j])[0]; cnt = ns[j, cs]; lab = np.repeat(cs, cnt); src = lab.copy()
        if typ[j] == 1: src = (base if cfg["coord"] else rng.permutation(C))[lab]
        elif typ[j] == 2: fl = rng.random(len(lab)) < 0.5; src[fl] = rng.integers(0, C, fl.sum())
        z = unit(kap * Pg[gof[j], src] + (3.0 if typ[j] == 3 else 1.0) * rng.standard_normal((len(lab), d))); z = unit(z + bias[j])
        S[j, cs] = np.add.reduceat(z, np.r_[0, np.cumsum(cnt)[:-1]], axis=0)
    cons = []
    for _ in range(cfg["nf"]):
        kc = int(rng.integers(max(3, C // 8), max(4, C // 2) + 1)); cl = rng.choice(C, kc, replace=False, p=pop); pi = np.zeros(C)
        sh = 0.7 * rng.dirichlet(0.5 * np.ones(kc)) + 0.3 / kc; pi[cl] = sh / sh.sum()
        ab = rng.dirichlet(2 * np.ones(G)); At = np.stack([rng.dirichlet(2.0 * ab * G + 1e-3) for _ in range(C)])
        Pt = unit(Pg + cfg["a1v"] * np.einsum("ck,kd->cd", rng.standard_normal((C, C)) / np.sqrt(C), A)[None])
        def samp(m):
            y = rng.choice(C, m, p=pi); g = np.array([rng.choice(G, p=At[c]) for c in y]); return unit(kap * Pt[g, y] + rng.standard_normal((m, d))), y
        Z, _ = samp(cfg["nt"]); zt, yt = samp(cfg["ntest"]); cons.append(dict(pi=pi, Z=Z, zt=zt, yt=yt))
    return dict(S=S, n=n, typ=typ, cons=cons, cfg=cfg)

# ----------------------------- baselines -----------------------------
def _acc_nearest(P1, has, cons): return float(np.mean([(np.argmax(np.where(has[None], c["zt"] @ P1.T, -np.inf), 1) == c["yt"]).mean() for c in cons]))
def fedproto(S, n, cons): return _acc_nearest(unit(S.sum(0) + 1e-12), n.sum(0) > 0, cons)

def acc_em(S, n, lab, cons, beta=20.0):
    P, av, _ = pool(S, n, lab); r = []
    for c in cons:
        pi, a, kp = em(c["Z"], P, av, beta, 40); r.append((predict(c["zt"], P, av, pi, a, kp) == c["yt"]).mean())
    return float(np.mean(r))

def single_pool_em(S, n, cons): return acc_em(S, n, np.zeros(len(S), int), cons)          # PADA-like: one pool + EM prior
def fedhpda(S, n, cons): return acc_em(S, n, np.arange(len(S)), cons)                   # per-lab trust, FP32

def kd3a_like(S, n, cons, tau=0.05):
    P1 = unit(S.sum(0) + 1e-12); has = n.sum(0) > 0; Pj = unit(S + 1e-12); ok = n > 0
    ag = np.array([(Pj[j][ok[j]] * P1[ok[j]]).sum(-1).mean() for j in range(len(S))]); w = np.exp((ag - ag.max()) / tau); w /= w.sum()
    return _acc_nearest(unit(np.einsum("j,jcd->cd", w, Pj * ok[..., None]) + 1e-12), has, cons)

def fedpals_like(S, n, cons, lam=0.05):
    N, C, d = S.shape; Pj = unit(S + 1e-12); ok = n > 0; Pi = (n / np.maximum(n.sum(1, keepdims=True), 1)).T; r = []
    for c in cons:
        Aug = np.vstack([Pi, np.diag(np.sqrt(lam / np.maximum(n.sum(1), 1)))]); al, _ = nnls(Aug, np.r_[c["pi"], np.zeros(N)], maxiter=5 * N); al /= max(al.sum(), 1e-12)
        has = (al[:, None] * ok).sum(0) > 0; r.append((np.argmax(np.where(has[None], c["zt"] @ unit(np.einsum("j,jcd->cd", al, Pj * ok[..., None]) + 1e-12).T, -np.inf), 1) == c["yt"]).mean())
    return float(np.mean(r))
