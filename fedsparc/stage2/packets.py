"""Class packets (count n, embedding sum s), bit-packed; ledger keyed by (contributor, class, encoder version) with exact retraction."""
import io, json
import numpy as np
from .quantization import allocate

def make_packet(X, y, C, bits, rng=None, version="v1", anchor_hash=""):
    """X: (n, d) unit embeddings, y: (n,) ids in [0, C), bits: (C,) ints in 1..16. Returns npz bytes."""
    rng = rng or np.random.default_rng(); d = X.shape[1]; cls = np.unique(y); counts, scales, packed, nb = [], [], [], []
    for c in cls:
        s = X[y == c].astype(np.float64).sum(0); b = int(bits[c]); m = float(np.abs(s).max() + 1e-12)
        delta = 2 * m / (2 ** b - 1); x = (s + m) / delta; lo = np.floor(x)
        code = (lo + (rng.random(d) < (x - lo))).astype(np.uint32)
        packed.append(np.packbits(((code[:, None] >> np.arange(b)[None]) & 1).astype(np.uint8).reshape(-1)))
        counts.append(int((y == c).sum())); scales.append(m); nb.append(b)
    buf = io.BytesIO()
    np.savez_compressed(buf, classes=cls.astype(np.int32), counts=np.array(counts, np.int32), scales=np.array(scales, np.float32), bits=np.array(nb, np.uint8),
                        d=np.int32(d), C=np.int32(C), data=np.concatenate(packed) if packed else np.zeros(0, np.uint8), lens=np.array([len(p) for p in packed], np.int32),
                        version=np.array(version), anchor_hash=np.array(anchor_hash))
    return buf.getvalue()

def read_header(blob):
    z = np.load(io.BytesIO(blob)); return dict(version=str(z["version"]), anchor_hash=str(z["anchor_hash"]), d=int(z["d"]), C=int(z["C"]),
                                              classes=z["classes"].tolist(), counts=z["counts"].tolist(), bits=z["bits"].tolist())

def read_packet(blob):
    """-> (S (C,d) float32 dequantized sums, n (C,), d, C)."""
    z = np.load(io.BytesIO(blob)); cls, cnt, sc, nb, d, C = z["classes"], z["counts"], z["scales"], z["bits"], int(z["d"]), int(z["C"])
    S = np.zeros((C, d), np.float32); n = np.zeros(C); off = 0
    for i, c in enumerate(cls):
        L = int(z["lens"][i]); b = int(nb[i]); raw = np.unpackbits(z["data"][off:off + L])[: d * b].reshape(d, b); off += L
        code = (raw.astype(np.uint32) << np.arange(b)[None]).sum(1); S[c] = code * (2 * float(sc[i]) / (2 ** b - 1)) - float(sc[i]); n[c] = cnt[i]
    return S, n, d, C

class Ledger:
    """In-memory ledger: pool = sum over ACTIVE contributors; retraction removes a contributor's sums exactly (subtraction)."""
    def __init__(self, C, d, dtype=np.float64):
        self.C, self.d, self.dt = C, d, dtype; self.S, self.n, self.active = {}, {}, {}
    def add(self, name, S, n, version="v1"):
        self.S[(name, version)] = S.astype(self.dt); self.n[(name, version)] = n.astype(self.dt); self.active[(name, version)] = True
    def retract(self, name, version="v1"): self.active[(name, version)] = False
    def restore(self, name, version="v1"): self.active[(name, version)] = True
    def total(self, version="v1"):
        keys = [k for k in self.S if k[1] == version and self.active[k]]
        S = sum((self.S[k] for k in keys), np.zeros((self.C, self.d), self.dt)); n = sum((self.n[k] for k in keys), np.zeros(self.C, self.dt)); return S, n
    def subtract_pool(self, S_total, n_total, name, version="v1"):
        """Incremental retraction: S_total - s_j. Equal to rebuilding the pool without j (tests: 4e-14 in float64)."""
        return S_total - self.S[(name, version)], n_total - self.n[(name, version)]

def importance_rule(n_jc, rho, N):
    """Deck slide 52: V_j = sum_c rho_c * n_jc / sum_j' n_j'c. Wait for device j if V_j > 1/N. n_jc: (N, C), rho: (C,)."""
    col = n_jc.sum(0, keepdims=True); share = n_jc / np.maximum(col, 1e-12); V = (rho[None] * share).sum(1)
    return V, V > 1.0 / N
