"""Farm (target / consumer) runtime for a Raspberry Pi. The farm's photos arrive unlabelled and never leave the device:
  download the shared student -> adjust it to the farm (partial AdaBN) -> embed -> find the farm's classes in steps (EM) -> predict.
  python -m fedsparc.devices.raspberry_farm fetch --farm farm1
  python -m fedsparc.devices.raspberry_farm run --farm farm1 --images datasets/field/farm1/images [--labels datasets/field/farm1_labeled]
--labels is only for scoring at the end. The method before these changes, for comparison: --adabn-strength 1 --class-threshold 0"""
import argparse, json, os, numpy as np, torch
from ..common.config import load_yaml, load_class_names, repo_root, server_url, server_key
from ..common.anchors import etf_anchors, anchor_hash
from ..common.models import EmbedNet
from ..common.transforms import eval_tf, strong_tf
from ..common.data import UnlabeledFolder, LabeledFolder, loader, pick_device, embed, load_ckpt
from ..stage1.adabn import adabn
from ..stage3.class_selection import retained, select_delta
from ..communication.api import Client

class PseudoLabeled(torch.utils.data.Dataset):
    """Chosen farm photos, distorted, with the labels the model gave them."""
    def __init__(self, files, idx, y, tf): self.f, self.i, self.y, self.tf = files, idx, y, tf
    def __len__(self): return len(self.i)
    def __getitem__(self, k):
        from PIL import Image
        return self.tf(Image.open(self.f[self.i[k]]).convert("RGB")), int(self.y[k])

def score(pred, y, names, pi):
    """Accuracy overall and per class. `mean_class_accuracy` counts every class the same, so a small class matters as much as a big one."""
    n = np.bincount(y, minlength=len(names)); per = {names[c]: dict(photos=int(n[c]), correct=int((pred[y == c] == c).sum()), accuracy=round(float((pred[y == c] == c).mean()), 4), real_share=round(float(n[c] / len(y)), 4), predicted_share=round(float(pi[c]), 4)) for c in np.where(n > 0)[0]}
    return dict(labeled_accuracy=float((pred == y).mean()), correct=int((pred == y).sum()), photos=len(y), mean_class_accuracy=float(np.mean([v["accuracy"] for v in per.values()])), share_error=round(float(np.abs(pi - n / len(y)).sum()), 4), per_class=per)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cmd", choices=["fetch", "run"]); ap.add_argument("--farm", required=True); ap.add_argument("--images"); ap.add_argument("--labels")
    ap.add_argument("--arch"); ap.add_argument("--ckpt"); ap.add_argument("--audit", action="store_true"); ap.add_argument("--no-adabn", action="store_true"); ap.add_argument("--adabn-strength", type=float); ap.add_argument("--class-threshold", type=float); ap.add_argument("--self-train", action="store_true", help="experimental")
    ap.add_argument("--max-images", type=int); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--device", default="auto"); ap.add_argument("--config"); ap.add_argument("--server"); ap.add_argument("--M", type=int); a = ap.parse_args(argv)
    R = repo_root(); ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); s3 = ex["stage3"]; dev = load_yaml(f"{R}/configs/devices.yaml")["devices"].get(a.farm, {}); device = pick_device(a.device)
    names = load_class_names(os.path.join(R, ex["class_mapping"])); C = len(names); A = etf_anchors(C, ex["embedding_dim"], ex["anchor_seed"]); size = ex.get("image_size", 224)
    arch = a.arch or dev.get("student", "mobilenet_v2"); ck = a.ckpt or f"{R}/checkpoints/{a.farm}_{arch}.pt"; build = lambda ar, dd: EmbedNet(ar, dd, False, ex["scale"])
    cl = Client(server_url(ex, a.server), a.farm, "farm", server_key(ex), arch, dev.get("hw", ""))
    if a.cmd == "fetch":
        tmp = cl.download_model(arch, ck + ".dl"); g = torch.load(tmp, map_location="cpu", weights_only=True)
        if g["anchor_hash"] != anchor_hash(A): raise SystemExit("The shared student uses other anchors. configs/ must be the same on every device.")
        os.replace(tmp, ck); print("downloaded global", arch, "->", ck, f"(run {g['run']}, round {g['round']})" if "round" in g else ""); return
    a.images = a.images or os.path.join(R, dev["data"]); pick = lambda v, k, d: s3.get(k, d) if v is None else v
    strength = 0.0 if a.no_adabn else float(pick(a.adabn_strength, "adabn_strength", 1.0)); thr = float(pick(a.class_threshold, "class_threshold", 0.0)); M = a.M or s3["M"]
    m, _ = load_ckpt(ck, build, device); photos = UnlabeledFolder(a.images, eval_tf(size), a.max_images); print(f"[{a.farm}] {arch}, {len(photos)} photos, AdaBN strength {strength}, class threshold {thr}", flush=True)
    if strength > 0: print("AdaBN:", adabn(m, loader(photos, a.bs, False, a.workers), device, strength=strength), flush=True)          # farm photos are already in mixed order
    see = lambda net, ds: embed(net, loader(ds, a.bs, False, a.workers), device); Z = see(m, photos)[0].astype(np.float64); model = cl.fit(Z, M=M, thr=thr)
    if a.self_train or s3.get("self_train"):
        from ..stage3.self_training import adapt
        cfg = s3.get("self_train_cfg", {}); full = cl.pull(M=M); strong = lambda i, y: loader(PseudoLabeled(photos.files, i, y, strong_tf(size)), a.bs, True, a.workers)
        m, st = adapt(m, lambda net: see(net, photos)[0], strong, full["P"], full["avail"], A, thr=max(thr, 1e-6), device=device, log=lambda s: print(s, flush=True), **cfg); model.update(st); Z = see(m, photos)[0].astype(np.float64)
    pi = model["pi"]; pred = cl.predict(model, Z)
    if thr > 0: keep = model["avail"].any(0); how = dict(class_threshold=thr)
    else: delta = select_delta(Z, model["P"], model["avail"]); keep = retained(pi, delta); how = dict(delta=delta)
    rep = dict(farm=a.farm, arch=arch, mode=model["mode"], labs=model["labs"], adabn_strength=strength, self_trained=bool(a.self_train or s3.get("self_train")), kappa=model["kap"], **how, n_images=len(Z), class_share={names[c]: round(float(pi[c]), 4) for c in np.argsort(-pi)[: max(10, int(keep.sum()))] if pi[c] > 0},
               lab_trust={names[c]: {str(l): round(float(model["a"][c, g]), 3) for l, g in zip(model["labs"], model["group_of"])} for c in np.where(keep)[0]}, retained=[names[c] for c in np.where(keep)[0]])
    if a.labels: Zl, yl = see(m, LabeledFolder(a.labels, names, eval_tf(size))); rep.update(score(cl.predict(model, Zl.astype(np.float64)), yl, names, pi))
    if a.audit: rep["audit_votes"] = cl.audit(Z, M=M)
    out = f"{R}/results/{a.farm}_report.json"; os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1); np.savez(f"{R}/results/{a.farm}_pred.npz", pred=pred, Z=Z.astype("float32"), files=np.array([os.path.basename(f) for f in photos.files]))
    print(f"[{a.farm}] kept {int(keep.sum())} of {int(cl.pull(M=M)['avail'].any(0).sum())} classes. Full report: {out}")
    if keep.sum() < 3: print(f"[{a.farm}] WARNING: almost every photo landed in one class. The shared model is probably undertrained or does not fit these photos; do not trust these predictions.")
    if not a.labels: print("\n".join(f"  {names[c]:52s} {100*pi[c]:5.1f}%" for c in np.argsort(-pi) if pi[c] > 0)); return
    print(f"{'class':52s} photos correct accuracy | real share, predicted share, trust in " + ", ".join(model["labs"]))
    for c, v in sorted(rep["per_class"].items(), key=lambda t: -t[1]["photos"]): print(f"{c:52s} {v['photos']:6d} {v['correct']:7d} {100*v['accuracy']:7.1f}% | {100*v['real_share']:5.1f}% {100*v['predicted_share']:5.1f}%   " + " ".join(f"{t:.2f}" for t in rep["lab_trust"].get(c, {}).values()))
    extra = [c for c in rep["retained"] if c not in rep["per_class"]]; print(f"classes kept by mistake: {', '.join(extra) or 'none'}\nACCURACY {100*rep['labeled_accuracy']:.1f}% ({rep['correct']} of {rep['photos']} photos) | mean over classes {100*rep['mean_class_accuracy']:.1f}%")

if __name__ == "__main__": main()
