"""Optional cold start (deck slide 36, corrected): regularised NNLS fit of class shares to the farm's mean embedding. Ridge pulls toward 1/C (not toward 1)."""
import numpy as np
from scipy.optimize import nnls

def cold_start(z, P, avail, eta=0.05):
    K, C, d = P.shape; w = avail.sum(0)                                   # class-agnostic prototype per class
    Pbar = (P * avail[..., None]).sum(0) / np.maximum(w, 1)[:, None]; zbar = z.mean(0); have = avail.any(0)
    Aug = np.vstack([Pbar.T, np.sqrt(eta) * np.eye(C)]); b = np.r_[zbar, np.sqrt(eta) * np.full(C, 1.0 / C)]
    pi, _ = nnls(Aug, b, maxiter=20 * C); pi = pi * have
    return pi / pi.sum() if pi.sum() > 0 else have / have.sum()
