"""Stochastic-rounding quantizer (deck slides 21-23) and reverse water-filling bit allocation (slides 26-28)."""
import heapq
import numpy as np

def quantize(S, bits, rng):
    """S: (..., d) sums. Grid m = max|s|, step Delta = 2m/(2^b - 1); stochastic rounding so E[q(s)] = s. `bits` broadcastable to S[..., :1]."""
    S = S.astype(np.float64); m = np.abs(S).max(-1, keepdims=True) + 1e-12
    delta = 2 * m / (2.0 ** bits - 1); x = (S + m) / delta; lo = np.floor(x)
    return ((lo + (rng.random(x.shape) < (x - lo))) * delta - m).astype(np.float32)

def quantize_cw(S, bits_c, rng):
    """Per-class bit widths: S (N, C, d), bits_c (C,)."""
    out = np.empty_like(S)
    for c in range(S.shape[1]): out[:, c] = quantize(S[:, c], int(bits_c[c]), rng)
    return out

def allocate(rho, bbar, bmin=2, bmax=8):
    """Greedy marginal-gain allocation (same integer solution as bisection on the water level). rho = class demand (sums to 1)."""
    C = len(rho); b = np.full(C, bmin); budget = int(round(bbar * C)) - bmin * C
    f = lambda c: -rho[c] * (4.0 ** -b[c] - 4.0 ** -(b[c] + 1)); h = [(f(c), c) for c in range(C)]; heapq.heapify(h)
    while budget > 0 and h:
        _, c = heapq.heappop(h)
        if b[c] >= bmax: continue
        b[c] += 1; budget -= 1; heapq.heappush(h, (f(c), c))
    return b

def demand_floor(rho, floor=0.1):
    """Mix a uniform floor into the estimated demand so classes unseen in round 1 do not get locked at the minimum (finding 11)."""
    rho = np.asarray(rho, np.float64); rho = rho / rho.sum(); return (1 - floor) * rho + floor / len(rho)

def packet_bytes(d, bits): return int(np.ceil(d * bits / 8)) + 2 + 4          # vector + scale m + exact count (deck slide 21)
