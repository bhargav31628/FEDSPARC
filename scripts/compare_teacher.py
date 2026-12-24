"""Is the federated student better than one lab alone? Scores this Jetson's own teacher and both federated students on the farms' LABELLED photos. Trains nothing and sends nothing.
  python scripts/compare_teacher.py --lab lab1        # ResNet-18, trained on lab1's photos only
  python scripts/compare_teacher.py --lab lab2        # ResNet-50, trained on lab2's photos only
direct    = nearest class anchor, no farm step: the same rule for every model, so this column is the fair comparison
farm step = partial AdaBN + stepwise class selection with this lab's own class prototypes. For the students the matching number is the Pi's ACCURACY line (it uses both labs' packets)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from fedsparc.common.anchors import anchor_hash, etf_anchors
from fedsparc.common.config import load_class_names, load_yaml, repo_root
from fedsparc.common.data import LabeledFolder, embed, load_ckpt, loader, pick_device
from fedsparc.common.models import EmbedNet
from fedsparc.common.transforms import eval_tf
from fedsparc.stage1.adabn import adabn
from fedsparc.stage3.class_selection import select_classes
from fedsparc.stage3.em import predict

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--lab", required=True); ap.add_argument("--farms", nargs="+", default=["datasets/field/farm1_labeled", "datasets/field/farm2_labeled"])
    ap.add_argument("--config"); ap.add_argument("--device", default="auto"); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args()
    R = repo_root(); ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); names = load_class_names(os.path.join(R, ex["class_mapping"])); C = len(names); A = etf_anchors(C, ex["embedding_dim"], ex["anchor_seed"]); device = pick_device(a.device); s3 = ex["stage3"]
    z = np.load(f"{R}/results/{a.lab}_emb.npz"); P = np.zeros((1, C, z["X"].shape[1])); have = np.zeros(C, bool)
    for c in np.unique(z["y"]): v = z["X"][z["y"] == c].astype(np.float64).mean(0); P[0, c] = v / (np.linalg.norm(v) + 1e-12); have[c] = True
    models = [(f"{a.lab} alone", f"{R}/checkpoints/{a.lab}_teacher.pt")] + [("federated", p) for s in ("mobilenet_v2", "mobilenet_v3_small") if os.path.exists(p := f"{R}/checkpoints/global_{s}.pt")]
    build = lambda ar, d: EmbedNet(ar, d, False, ex["scale"]); out = {}
    for root in a.farms:
        ds = LabeledFolder(root if os.path.isabs(root) else os.path.join(R, root), names, eval_tf(ex.get("image_size", 224))); y = np.array(ds.targets); see = lambda m: embed(m, loader(ds, a.bs, False, a.workers), device)[0].astype(np.float64)
        acc = lambda p: dict(accuracy=float((p == y).mean()), mean_class_accuracy=float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)])))
        print(f"\n{os.path.basename(root.rstrip('/'))}: {len(y)} photos, {len(np.unique(y))} classes ({a.lab} knows {int(have[np.unique(y)].sum())} of them)\n{'model':34s}  direct (mean over classes)   farm step")
        for who, path in models:
            m, ck = load_ckpt(path, build, device)
            if ck["anchor_hash"] != anchor_hash(A): raise SystemExit(f"{path} uses other anchors.")
            alone = who != "federated"; S = see(m) @ A.T; r = dict(direct=acc(np.where(have[None], S, -9.0).argmax(1) if alone else S.argmax(1))); txt = "see the Pi's ACCURACY line"
            if alone:
                torch.manual_seed(0); adabn(m, loader(ds, 16, True, a.workers), device, strength=float(s3.get("adabn_strength", 1.0))); Z = see(m); keep, pi, t, k = select_classes(Z, P, have[None], float(s3.get("class_threshold", 0.3)))
                r["farm_step"] = acc(predict(Z, P, (have & keep)[None], pi, t, k)); txt = f"{100*r['farm_step']['accuracy']:.1f}%"
            out.setdefault(os.path.basename(root.rstrip("/")), {})[f"{who} {ck['arch']}"] = r; print(f"{who + ' ' + ck['arch']:34s}  {100*r['direct']['accuracy']:5.1f}% ({100*r['direct']['mean_class_accuracy']:.1f}%)              {txt}", flush=True)
    p = f"{R}/results/{a.lab}_vs_federated.json"; json.dump(out, open(p, "w"), indent=1); print("\nsaved", p)

if __name__ == "__main__": main()
