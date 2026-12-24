"""Retained-class selection (deck slide 40, corrected): keep classes with estimated share pi_c >= delta / C. Default delta in [0.02, 0.1], not 0.4."""
import numpy as np
from .em import em, mix_ll

def retained(pi, delta=0.05): return pi >= delta / len(pi)

def select_delta(z, P, avail, grid=(0.02, 0.05, 0.1, 0.2, 0.4), tol=0.01):
    """Label-free: the largest delta whose restriction to retained classes loses < tol nats/sample of held-out likelihood."""
    h = len(z) // 2; pi, a, kp = em(z[:h], P, avail, 20.0, 25); base = mix_ll(z[h:], P, avail, pi, a, kp).mean(); best = grid[0]
    for dl in grid:
        keep = retained(pi, dl); av2 = avail & keep[None]; pi2 = pi * keep
        if pi2.sum() == 0: break
        pi2 = pi2 / pi2.sum(); ll = mix_ll(z[h:], P, av2, pi2, a, kp).mean()
        if base - ll < tol: best = dl
    return best

def select_classes(z, P, avail, thr=0.3, beta=20.0, max_drop=0.25, max_steps=20):
    """Which classes does this farm have? Refit EM, drop the weakest classes (share below thr / number of classes still in play, at most max_drop of them at once), repeat until none is that weak.
    Dropping in steps lets photos of a dropped class move to a similar class before the next decision. Returns (keep (C,), pi, a, kappa); pi is 0 for every dropped class."""
    keep = avail.any(0).copy()
    for _ in range(max_steps):
        av = avail & keep[None]; pi, a, kap = em(z, P, av, beta)
        weak = np.where(keep & (pi < thr / keep.sum()))[0]
        if len(weak) == 0 or keep.sum() - len(weak) < 1: break
        keep[weak[np.argsort(pi[weak])][: max(1, int(max_drop * keep.sum()))]] = False
    return keep, pi, a, kap
