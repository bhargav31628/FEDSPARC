"""Lab (source / contributor) runtime for a Jetson. Subcommands: teacher | embed | packet | distill | upload-model.
Typical order on Jetson 1:  teacher -> embed -> packet     and for Stage 1:  distill --upload
  python -m fedsparc.devices.jetson_lab teacher --lab lab1 --data datasets/lab1 --epochs 10
NOTE: written before the hardware arrived - the tiny-model path is unit tested, ResNet-50 on a real Jetson is not."""
import argparse, os, sys, numpy as np, torch
from ..common.config import load_yaml, load_class_names, repo_root
from ..common.anchors import etf_anchors, anchor_hash, class_hash
from ..common.models import EmbedNet
from ..common.transforms import train_tf, eval_tf
from ..common.data import LabeledFolder, loader, pick_device, embed, save_ckpt, load_ckpt
from ..stage1.teachers import train_teacher, evaluate_anchor_acc
from ..stage1.distillation import distill_epoch
from ..communication.api import Client

def setup(a):
    R = repo_root(); ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); dev = load_yaml(f"{R}/configs/devices.yaml")["devices"].get(a.lab, {})
    names = load_class_names(os.path.join(R, ex["class_mapping"])); A = etf_anchors(len(names), ex["embedding_dim"], ex["anchor_seed"])
    return R, ex, dev, names, A, anchor_hash(A), class_hash(names), pick_device(a.device)

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["teacher", "embed", "packet", "distill", "upload-model"]); ap.add_argument("--lab", required=True)
    ap.add_argument("--data"); ap.add_argument("--ckpt"); ap.add_argument("--emb"); ap.add_argument("--out"); ap.add_argument("--arch"); ap.add_argument("--epochs", type=int)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--pretrained", action="store_true"); ap.add_argument("--device", default="auto")
    ap.add_argument("--config"); ap.add_argument("--upload", action="store_true"); ap.add_argument("--server"); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args(argv)
    R, ex, dev, names, A, ah, ch, device = setup(a); d, C, size = ex["embedding_dim"], len(names), ex.get("image_size", 224)
    ck_t = a.ckpt or f"{R}/checkpoints/{a.lab}_teacher.pt"; build = lambda arch, dd: EmbedNet(arch, dd, False, ex["scale"])
    if a.cmd == "teacher":
        arch = a.arch or dev.get("teacher", "resnet50"); ds = LabeledFolder(a.data or dev["data"], names, train_tf(size)); m = EmbedNet(arch, d, a.pretrained, ex["scale"])
        print(f"[{a.lab}] teacher {arch} on {len(ds)} images, device {device}")
        train_teacher(m, loader(ds, a.bs, True, a.workers), A, a.epochs or ex["stage1"]["teacher_epochs"], a.lr, device, amp=device == "cuda")
        print("train anchor accuracy %.3f" % evaluate_anchor_acc(m, loader(LabeledFolder(a.data or dev["data"], names, eval_tf(size)), a.bs, False, a.workers), A, device))
        save_ckpt(ck_t, m, dict(arch=arch, d=d, anchor_hash=ah, class_hash=ch, n=len(ds), lab=a.lab)); print("saved", ck_t)
    elif a.cmd == "embed":
        m, ck = load_ckpt(a.ckpt or ck_t, build, device); assert ck["anchor_hash"] == ah, "checkpoint was trained with different anchors"
        X, y = embed(m, loader(LabeledFolder(a.data or dev["data"], names, eval_tf(size)), a.bs, False, a.workers), device)
        out = a.out or f"{R}/results/{a.lab}_emb.npz"; os.makedirs(os.path.dirname(out), exist_ok=True); np.savez(out, X=X, y=y, arch=ck["arch"]); print("saved", out, X.shape)
    elif a.cmd == "packet":
        z = np.load(a.emb or f"{R}/results/{a.lab}_emb.npz"); cl = Client(a.server or ex["server"]["url"], a.lab, "lab", ex["server"]["key"], str(z.get("arch", "")), dev.get("hw", ""))
        print(cl.upload_packet(z["X"].astype(np.float64), z["y"], C, ex["bits_avg"], ex.get("version", "v1"), ah))
    elif a.cmd == "distill":
        teacher, ckt = load_ckpt(ck_t, build, device); arch = a.arch or dev.get("student", "mobilenet_v2"); ds = LabeledFolder(a.data or dev["data"], names, train_tf(size))
        torch.manual_seed(ex.get("student_init_seed", 0))             # SAME init on every lab: FedAvg of independently initialised nets is invalid (deck slide 10 gate)
        stu = EmbedNet(arch, d, a.pretrained, ex["scale"]).to(device); opt = torch.optim.AdamW(stu.parameters(), lr=a.lr); s1 = ex["stage1"]["distill"]; ld = loader(ds, a.bs, True, a.workers)
        for ep in range(a.epochs or s1["epochs"]):
            l = distill_epoch(teacher, stu, ld, A, opt, device, s1["alpha"], s1["beta"], s1["gamma"], s1["T"], amp=device == "cuda"); print(f"[distill] epoch {ep+1} {l}")
        out = a.out or f"{R}/checkpoints/{a.lab}_student_{arch}.pt"; save_ckpt(out, stu, dict(arch=arch, d=d, anchor_hash=ah, class_hash=ch, n=len(ds), lab=a.lab)); print("saved", out)
        if a.upload: a.cmd = "upload-model"; a.ckpt = out
    if a.cmd == "upload-model":
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cl = Client(a.server or ex["server"]["url"], a.lab, "lab", ex["server"]["key"], ck["arch"], dev.get("hw", ""))
        print(cl.upload_model(a.ckpt, ck["n"], ck["arch"], ck["d"], ck["anchor_hash"], ck["class_hash"]))

if __name__ == "__main__": main()
