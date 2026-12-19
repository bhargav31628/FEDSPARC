"""Random synthetic worlds (random N, classes, dimension, domains, shift, corruption) -> results/synthetic_suite.csv.
  python scripts/run_synthetic_suite.py --worlds 48 --part 0 --parts 2     (run parts in parallel)
  python scripts/run_synthetic_suite.py --summarize                         (win rates + paired Wilcoxon tests)"""
import argparse, csv, glob, os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.common import synthetic as syn
from scripts.evaluate import run_methods
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

def sample_cfg(rng):
    N = int(rng.choice([2, 3, 5, 10, 20, 40, 60, 100, 150])); C = int(rng.choice([12, 20, 38, 60])); d = int(rng.choice([64, 128]))
    return dict(N=N, C=C, d=max(d, C), G=int(rng.integers(1, min(6, N) + 1)), shift=float(rng.uniform(1.5, 4.0)), mis=float(rng.uniform(0, 0.5)), a1v=float(rng.uniform(0, 0.5)),
                bad_frac=float(rng.choice([0, 0.1, 0.2, 0.3])) if N >= 5 else float(rng.choice([0, 0.5])) if N == 2 and False else 0.0,
                bad_kind=str(rng.choice(["swap", "noise", "sensor", "mixed"])), coord=bool(rng.random() < 0.5), cov=(float(rng.uniform(0.3, 0.6)), 0.9), nf=3)

def summarize():
    from scipy.stats import wilcoxon
    rows = [r for f in glob.glob(f"{OUT}/synthetic_suite_part*.csv") for r in csv.DictReader(open(f))]; methods = [k for k in rows[0] if k.startswith("m_")]
    print(f"{len(rows)} random worlds"); 
    for m in methods: print(f"  {m[2:]:34s} mean {np.mean([float(r[m]) for r in rows]):.3f}")
    ref = "m_FedSPARC v2"
    for m in methods:
        if m == ref: continue
        d = np.array([float(r[ref]) - float(r[m]) for r in rows]); w = (d > 0.005).mean(); l = (d < -0.005).mean()
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(f"  FedSPARC v2 - {m[2:]:30s} mean diff {d.mean():+.3f}  wins {w:.0%} losses {l:.0%}  Wilcoxon p={p:.2g}")
    for lo, hi, name in [(0, 49, "N < 50 (HPDA mode)"), (50, 10**6, "N >= 50 (group mode)")]:
        sub = [r for r in rows if lo <= int(r["N"]) <= hi]
        if sub: print(f"  {name}: n={len(sub)}  " + "  ".join(f"{m[2:].split(' (')[0][:14]} {np.mean([float(r[m]) for r in sub]):.3f}" for m in methods))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worlds", type=int, default=48); ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--summarize", action="store_true"); a = ap.parse_args()
    if a.summarize: summarize(); sys.exit()
    os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/synthetic_suite_part{a.part}.csv"; w = None
    for i in range(a.part, a.worlds, a.parts):
        rng = np.random.default_rng(1000 + i); cfg = sample_cfg(rng); t = time.time(); world = syn.make_world(cfg, i)
        o, r = run_methods(world["S"], world["n"], world["cons"], np.random.default_rng(i), world["typ"])
        row = {"world": i, **{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, "mode": r["mode"], "M": r["M"], "retracted": len(r["retracted"]),
               "bad": int((world["typ"] > 0).sum()), **{f"m_{k}": round(v, 4) for k, v in o.items()}, "secs": round(time.time() - t, 1)}
        if w is None: f = open(fn, "w", newline=""); w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
        w.writerow(row); f.flush(); print(f"world {i}: N={cfg['N']} C={cfg['C']} bad={row['bad']} -> FedSPARC {o['FedSPARC v2']:.3f} HPDA {o['FedHPDA (per-lab trust, FP32)']:.3f} single {o['single pool + EM (PADA-like)']:.3f} ({row['secs']}s)", flush=True)
