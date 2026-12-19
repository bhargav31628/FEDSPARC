"""Compare FedSPARC with baselines. Two modes:
  python scripts/evaluate.py --synthetic N=100,bad_frac=0.2      (one synthetic world; many seeds)
  python scripts/evaluate.py --labs lab1.npz lab2.npz --farms farm1.npz farm2.npz --classes 38    (real embeddings from the devices)
npz files: X (n,d) unit embeddings, y (n,) class ids (farm y is optional and only used for scoring)."""
import argparse, json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.pipeline import fedsparc, classify
from fedsparc.common import synthetic as syn

def run_methods(S, n, cons, rng, typ=None):
    out = {"FedProto-like": syn.fedproto(S, n, cons), "single pool + EM (PADA-like)": syn.single_pool_em(S, n, cons), "KD3A-like": syn.kd3a_like(S, n, cons)}
    if len(S) <= 300: out["FedPALS-like (true shares)"] = syn.fedpals_like(S, n, cons)
    out["FedHPDA (per-lab trust, FP32)"] = syn.fedhpda(S, n, cons)
    res = fedsparc(S, n, [c["Z"] for c in cons], rng); out["FedSPARC v2"] = float(np.mean([(classify(res, i, c["zt"]) == c["yt"]).mean() for i, c in enumerate(cons)]))
    if typ is not None and (typ == 0).any(): g = typ == 0; out["oracle (clean labs only)"] = syn.fedhpda(S[g], n[g], cons) if g.sum() < 50 else syn.acc_em(S[g], n[g], np.arange(g.sum()) % 6, cons)
    return out, res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--labs", nargs="*"); ap.add_argument("--farms", nargs="*"); ap.add_argument("--classes", type=int); ap.add_argument("--bits", type=float, default=4.0); a = ap.parse_args()
    if a.synthetic is not None:
        cfg = {}
        for kv in filter(None, a.synthetic.split(",")):
            k, v = kv.split("="); cfg[k] = v if k == "bad_kind" else (v == "True" if v in ("True", "False") else float(v) if "." in v else int(v))
        rows = []
        for s in range(a.seeds):
            w = syn.make_world(cfg, s); o, r = run_methods(w["S"], w["n"], w["cons"], np.random.default_rng(s), w["typ"]); rows.append(o)
            print(f"seed {s}: mode {r['mode']} M {r['M']} retracted {len(r['retracted'])} (bad present {(w['typ']>0).sum()})", flush=True)
        for k in rows[0]: v = [r[k] for r in rows]; print(f"  {k:34s} {np.mean(v):.3f} (sd {np.std(v):.3f})")
    else:
        C = a.classes; labs = [np.load(p) for p in a.labs]; farms = [np.load(p) for p in a.farms]; d = labs[0]["X"].shape[1]; rng = np.random.default_rng(0)
        S = np.zeros((len(labs), C, d)); n = np.zeros((len(labs), C))
        for j, z in enumerate(labs):
            for c in np.unique(z["y"]): S[j, c] = z["X"][z["y"] == c].sum(0); n[j, c] = (z["y"] == c).sum()
        cons = [dict(Z=f["X"], zt=f["X"], yt=f["y"] if "y" in f.files else np.zeros(len(f["X"]), int), pi=np.ones(C) / C) for f in farms]
        o, r = run_methods(S, n, cons, rng); print(json.dumps(dict(mode=r["mode"], M=r["M"], retracted=r["retracted"]), indent=1))
        for k, v in o.items(): print(f"  {k:34s} {v:.3f}")
if __name__ == "__main__": main()
