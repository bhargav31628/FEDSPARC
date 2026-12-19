"""Fixed ETF class anchors (deck slide 8): C unit vectors with pairwise cosine -1/(C-1), fixed before any training."""
import hashlib, json
import numpy as np

def etf_anchors(C, d, seed=0):
    """A = sqrt(C/(C-1)) * U (I - 11^T/C) with U in R^{d x C} orthonormal columns. Returns (C, d) float32, rows unit norm."""
    if d < C: raise ValueError(f"need d >= C for an orthonormal U (got d={d}, C={C})")
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((d, C)))[0]
    A = np.sqrt(C / (C - 1.0)) * U @ (np.eye(C) - np.ones((C, C)) / C)
    return A.T.astype(np.float32)

def verify_etf(A, tol=1e-4):
    """Max deviation from unit norm and from the ETF pairwise cosine -1/(C-1)."""
    C = len(A); G = A.astype(np.float64) @ A.astype(np.float64).T
    off = G[~np.eye(C, dtype=bool)]
    return dict(norm_err=float(np.abs(np.diag(G) - 1).max()), cos_err=float(np.abs(off + 1.0 / (C - 1)).max()),
                ok=bool(np.abs(np.diag(G) - 1).max() < tol and np.abs(off + 1.0 / (C - 1)).max() < tol))

def anchor_hash(A):
    return hashlib.sha256(np.round(np.asarray(A, np.float64), 5).tobytes()).hexdigest()[:12]

def class_hash(class_names):
    return hashlib.sha256(json.dumps(list(class_names)).encode()).hexdigest()[:12]

def save_anchors(path, A, class_names):
    np.savez(path, A=A, hash=anchor_hash(A), class_hash=class_hash(class_names), classes=np.array(class_names))

def load_anchors(path):
    z = np.load(path, allow_pickle=False); return z["A"], str(z["hash"]), list(z["classes"])
