"""Where does a farm lose accuracy? Compares the full pipeline with simpler and "cheating" versions on the farm's LABELLED copy. Trains nothing, changes nothing on the server.
  python scripts/diagnose_farm.py --farm farm1 --labels datasets/big/farm1_labeled
Rows marked * use the true labels or the true class list: they are upper bounds for analysis, never results to report."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from fedsparc.common.anchors import etf_anchors
from fedsparc.common.config import load_class_names, load_yaml, repo_root, server_key, server_url
from fedsparc.common.data import LabeledFolder, embed, load_ckpt, loader, pick_device
from fedsparc.common.models import EmbedNet
from fedsparc.common.transforms import eval_tf
from fedsparc.communication.api import Client
from fedsparc.stage1.adabn import adabn
from fedsparc.stage3.em import em, predict
from fedsparc.stage3.class_selection import select_classes

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--farm", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--arch"); ap.add_argument("--ckpt"); ap.add_argument("--server"); ap.add_argument("--config"); ap.add_argument("--device", default="auto"); ap.add_argument("--bs", type=int, default=16); a = ap.parse_args()
    R = repo_root(); ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); dev = load_yaml(f"{R}/configs/devices.yaml")["devices"].get(a.farm, {}); arch = a.arch or dev.get("student", "mobilenet_v2"); device = pick_device(a.device)
    names = load_class_names(os.path.join(R, ex["class_mapping"])); C = len(names); A = etf_anchors(C, ex["embedding_dim"], ex["anchor_seed"]); crop = np.array([n.split("___")[0] for n in names])
    pl = Client(server_url(ex, a.server), a.farm, "farm", server_key(ex), arch, dev.get("hw", "")).pull(M=ex["stage3"]["M"]); P, av = pl["P"], pl["avail"]; have = av.any(0)
    ds = LabeledFolder(a.labels, names, eval_tf(ex.get("image_size", 224))); ld = loader(ds, a.bs, False, 2); y = np.array(ds.targets); true = np.bincount(y, minlength=C) / len(y); own = true > 0
    # AdaBN needs mixed batches; the labelled folder is sorted by class
    mixed = loader(ds, a.bs, True, 2); out = dict(farm=a.farm, arch=arch, n=len(y), rows={})
    print(f"{a.farm} {arch}: {len(y)} photos, {own.sum()} real classes | always guessing the biggest class = {100*true.max():.1f}%\n{'':44s} accuracy  right crop  classes used")
    def row(name, p):
        acc, cr = float((p == y).mean()), float((crop[p] == crop[y]).mean()); out["rows"][name] = dict(accuracy=acc, crop_accuracy=cr); print(f"{name:44s} {100*acc:7.1f}%  {100*cr:8.1f}%  {len(set(p.tolist())):6d}", flush=True); return p
    for ab in (1.0, 0.25, 0.0):
        m, _ = load_ckpt(a.ckpt or f"{R}/checkpoints/{a.farm}_{arch}.pt", lambda ar, d: EmbedNet(ar, d, False, ex["scale"]), device); t = f"AdaBN {ab:g}" if ab else "no AdaBN"
        if ab: adabn(m, mixed, device, strength=ab)
        Z = embed(m, ld, device)[0].astype(np.float64); cos = np.where(av[None], np.einsum("nd,kcd->nkc", Z, P), -9.0).max(1); anc = np.where(have[None], Z @ A.T, -9.0); pi, tr, kap = em(Z, P, av)
        full = row(f"{t} | full pipeline (EM)", predict(Z, P, av, pi, tr, kap))
        kp, p2, t2, k2 = select_classes(Z, P, av); row(f"{t} | stepwise class selection", predict(Z, P, av & kp[None], p2, t2, k2))
        row(f"{t} | EM, class shares ignored", predict(Z, P, av, have / have.sum(), tr, kap))
        row(f"{t} | nearest lab prototype, no EM", cos.argmax(1)); row(f"{t} | nearest fixed anchor, no EM", anc.argmax(1))
        row(f"{t} | EM + true class list *", predict(Z, P, av & own[None], *em(Z, P, av & own[None])))
        row(f"{t} | nearest prototype + true class list *", np.where(own[None], cos, -9.0).argmax(1))
        cents = np.stack([Z[y == c].mean(0) if own[c] else np.zeros(Z.shape[1]) for c in range(C)]); n = np.bincount(y, minlength=C)[y][:, None]      # leave-one-out class means of the farm itself
        S = Z @ (cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-12)).T; loo = cents[y] * n - Z; S[np.arange(len(y)), y] = (Z * loo).sum(1) / (np.linalg.norm(loo, axis=1) + 1e-12); row(f"{t} | farm's own labelled class means *", np.where(own[None], S, -9.0).argmax(1))
        if ab == 1:
            top = np.argsort(-np.bincount(full, minlength=C))[:5]; out["top"] = {names[c]: [float((full == c).mean()), float(true[c])] for c in top}
            print("  most predicted (predicted vs real): " + ", ".join(f"{names[c]} {100*(full==c).mean():.0f}% vs {100*true[c]:.0f}%" for c in top))
    p = f"{R}/results/{a.farm}_diagnosis.json"; os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(out, open(p, "w"), indent=1); print("saved", p)

if __name__ == "__main__": main()
