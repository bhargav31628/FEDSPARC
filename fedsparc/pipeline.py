"""The recurring FedSPARC loop on embeddings (round 1 uniform bits -> demand -> water-filling -> group -> audit -> consumer EM)."""
import numpy as np
from . import N_THR
from .stage2.quantization import quantize, quantize_cw, allocate, demand_floor
from .stage2.grouping import group, pool, choose_M
from .stage3.em import em, predict
from .stage3.audit import candidates, verify

def fedsparc(S0, n, Zs, rng, bbar=4.0, n_thr=N_THR, audit=True, M_default=6):
    """S0: (N,C,d) exact class sums per lab; n: (N,C) counts; Zs: list of consumer unlabeled embeddings. Returns a result dict incl. the pooled model."""
    N, C, d = S0.shape; mode = "HPDA" if N < n_thr else "GROUP"
    grouping = (lambda S, nn, M: np.arange(len(S))) if mode == "HPDA" else (lambda S, nn, M: group(S, nn, M))
    S1 = quantize(S0, bbar, rng); P1, av1, _ = pool(S1, n, grouping(S1, n, M_default))                       # round 1: uniform bits
    rho = demand_floor(np.mean([em(Z, P1, av1, 20.0, 30)[0] for Z in Zs], 0)); bits = allocate(rho, bbar)      # demand -> water-filling
    S2 = quantize_cw(S0, bits, rng)
    M = N if mode == "HPDA" else choose_M(S2, n, Zs); lab = grouping(S2, n, M); retracted = []
    if audit and N >= 3:
        retracted = verify(S2, n, lab, Zs, candidates(S2, n, lab, mode))
    keep = np.ones(N, bool); keep[retracted] = False; S3, n3 = S2[keep], n[keep]; lab3 = grouping(S3, n3, min(M, int(keep.sum())))
    P, av, nk = pool(S3, n3, lab3); fits = [em(Z, P, av, 20.0, 40) for Z in Zs]
    return dict(mode=mode, M=int(M), bits=bits, retracted=retracted, P=P, avail=av, group_of=lab3, fits=fits)

def classify(res, ci, Z): pi, a, kap = res["fits"][ci]; return predict(Z, res["P"], res["avail"], pi, a, kap)
