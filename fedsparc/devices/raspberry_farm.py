"""Farm (target / consumer) runtime for a Raspberry Pi: download student -> AdaBN on local unlabeled images -> embed -> pull pooled prototypes -> EM -> predict.
  python -m fedsparc.devices.raspberry_farm run --farm farm1 --images datasets/farm1 [--labels datasets/farm1_labeled] [--audit]
NOTE: written before the hardware arrived - the CPU path is tested with a tiny model, MobileNet on a real Pi is not."""
import argparse, json, os, numpy as np, torch
from ..common.config import load_yaml, load_class_names, repo_root, server_url, server_key
from ..common.anchors import etf_anchors, anchor_hash
from ..common.models import EmbedNet
from ..common.transforms import eval_tf
from ..common.data import UnlabeledFolder, LabeledFolder, loader, pick_device, embed, load_ckpt, save_ckpt
from ..stage1.adabn import adabn
from ..stage3.class_selection import retained, select_delta
from ..communication.api import Client

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fetch", "run"]); ap.add_argument("--farm", required=True); ap.add_argument("--images"); ap.add_argument("--labels")
    ap.add_argument("--arch"); ap.add_argument("--ckpt"); ap.add_argument("--audit", action="store_true"); ap.add_argument("--no-adabn", action="store_true"); ap.add_argument("--max-images", type=int)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--device", default="auto"); ap.add_argument("--config"); ap.add_argument("--server"); ap.add_argument("--M", type=int); a = ap.parse_args(argv)
    R = repo_root(); ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); dev = load_yaml(f"{R}/configs/devices.yaml")["devices"].get(a.farm, {}); device = pick_device(a.device)
    names = load_class_names(os.path.join(R, ex["class_mapping"])); C = len(names); A = etf_anchors(C, ex["embedding_dim"], ex["anchor_seed"]); size = ex.get("image_size", 224)
    arch = a.arch or dev.get("student", "mobilenet_v2"); ck = a.ckpt or f"{R}/checkpoints/{a.farm}_{arch}.pt"; build = lambda ar, dd: EmbedNet(ar, dd, False, ex["scale"])
    cl = Client(server_url(ex, a.server), a.farm, "farm", server_key(ex), arch, dev.get("hw", ""))
    if a.cmd == "fetch":
        tmp = cl.download_model(arch, ck + ".dl"); g = torch.load(tmp, map_location="cpu", weights_only=True); assert g["anchor_hash"] == anchor_hash(A), "global student uses different anchors"
        os.replace(tmp, ck); print("downloaded global", arch, "->", ck); return
    a.images = a.images or os.path.join(R, dev["data"])
    m, meta = load_ckpt(ck, build, device)
    if not a.no_adabn: print("AdaBN:", adabn(m, loader(UnlabeledFolder(a.images, eval_tf(size), a.max_images), a.bs, False, 2), device))
    Z, _ = embed(m, loader(UnlabeledFolder(a.images, eval_tf(size), a.max_images), a.bs, False, 2), device); Z = Z.astype(np.float64)
    M = a.M or ex["stage3"]["M"]; model = cl.fit(Z, M=M); pi = model["pi"]; delta = select_delta(Z, model["P"], model["avail"]); keep = retained(pi, delta); pred = cl.predict(model, Z)
    rep = dict(farm=a.farm, arch=arch, mode=model["mode"], labs=model["labs"], kappa=model["kap"], delta=delta, n_images=len(Z),
               class_share={names[c]: round(float(pi[c]), 4) for c in np.argsort(-pi)[:10]}, retained=[names[c] for c in np.where(keep)[0]])
    if a.labels:
        Zl, yl = embed(m, loader(LabeledFolder(a.labels, names, eval_tf(size)), a.bs, False, 2), device); rep["labeled_accuracy"] = float((cl.predict(model, Zl.astype(np.float64)) == yl).mean())
    if a.audit: rep["audit_votes"] = cl.audit(Z, M=M)
    out = f"{R}/results/{a.farm}_report.json"; os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1); np.savez(f"{R}/results/{a.farm}_pred.npz", pred=pred, Z=Z.astype("float32"))
    print(json.dumps(rep, indent=1))

if __name__ == "__main__": main()
