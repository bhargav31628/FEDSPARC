"""Lab (labelled source) runtime for a Jetson. One command does the whole job, resumes after a crash, and waits for the other lab:
  python -m fedsparc.devices.jetson_lab all --lab lab1 --pretrained
Its parts, which can also be run alone:
  teacher    train this lab's teacher (ResNet-18 on lab1, ResNet-50 on lab2: see configs/devices.yaml)
  federate   train BOTH students (MobileNetV2 and MobileNetV3-Small) from the teacher, in rounds averaged by the Mac
  embed      embed the labelled photos with the teacher
  packet     send the class packet (counts + compressed embedding sums)
Old one-shot baseline, kept for comparison: distill --upload, then scripts/aggregate_students.py."""
import argparse, csv, os, time, numpy as np, requests, torch
from ..common.config import load_yaml, load_class_names, repo_root, server_url, server_key
from ..common.anchors import etf_anchors, anchor_hash, class_hash
from ..common.models import EmbedNet
from ..common.transforms import train_tf, eval_tf
from ..common.data import LabeledFolder, loader, pick_device, embed, save_ckpt, load_ckpt
from ..stage1.teachers import train_teacher, evaluate_anchor_acc
from ..stage1.distillation import distill_epoch
from ..stage1.balance import log_prior
from ..stage1.federation import pack, unpack
from ..communication.api import Client

class Lab:
    def __init__(self, a):
        R = repo_root(); self.a, self.R = a, R; self.ex = ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); self.dev = dev = load_yaml(f"{R}/configs/devices.yaml")["devices"].get(a.lab, {})
        self.names = load_class_names(os.path.join(R, ex["class_mapping"])); self.d, self.C, self.size = ex["embedding_dim"], len(self.names), ex.get("image_size", 224)
        self.A = etf_anchors(self.C, self.d, ex["anchor_seed"]); self.ah, self.ch = anchor_hash(self.A), class_hash(self.names); self.device = pick_device(a.device)
        self.data = a.data or os.path.join(R, dev.get("data", f"datasets/{a.lab}")); val = a.val or (None if a.data else dev.get("val") and os.path.join(R, dev["val"])); self.val = val if val and os.path.isdir(val) else None
        self.teacher_path = f"{R}/checkpoints/{a.lab}_teacher.pt"; self.emb_path = a.emb or a.out or f"{R}/results/{a.lab}_emb.npz"

    def build(self, arch, d=None): return EmbedNet(arch, d or self.d, False, self.ex["scale"])
    def client(self, arch=""): return Client(server_url(self.ex, self.a.server), self.a.lab, "lab", server_key(self.ex), arch, self.dev.get("hw", ""))
    def loader(self, root, train=False): return loader(LabeledFolder(root, self.names, (train_tf if train else eval_tf)(self.size)), self.a.bs, train, self.a.workers)
    def prior(self, ld):
        """Offsets that correct this lab's class imbalance and leave out classes it does not have (None = switched off)."""
        t = self.ex["stage1"].get("balance"); return None if t is None else log_prior(ld.dataset.targets, self.C, float(t))
    def meta(self, arch, n): return dict(arch=arch, d=self.d, anchor_hash=self.ah, class_hash=self.ch, n=n, lab=self.a.lab)
    def load_teacher(self):
        if not os.path.exists(self.a.ckpt or self.teacher_path): raise SystemExit(f"No teacher at {self.a.ckpt or self.teacher_path}. Run the 'teacher' step first.")
        m, ck = load_ckpt(self.a.ckpt or self.teacher_path, self.build, self.device)
        if (ck["anchor_hash"], ck["class_hash"]) != (self.ah, self.ch): raise SystemExit("This teacher was trained with other anchors or classes. Train it again.")
        return m, ck

    # ---- steps ----
    def teacher(self):
        a = self.a; arch = a.arch or self.dev.get("teacher", "resnet50"); ld = self.loader(self.data, True); m = EmbedNet(arch, self.d, a.pretrained, self.ex["scale"])
        print(f"[{a.lab}] teacher {arch} on {len(ld.dataset)} photos, device {self.device}", flush=True)
        train_teacher(m, ld, self.A, a.epochs or self.ex["stage1"]["teacher_epochs"], a.lr or 1e-3, self.device, amp=self.device == "cuda", log=lambda s: print(s, flush=True), prior=self.prior(ld))
        which = "validation" if self.val else "TRAINING-photo"
        print(f"[{a.lab}] teacher {which} accuracy %.3f" % evaluate_anchor_acc(m, self.loader(self.val or self.data), self.A, self.device))
        save_ckpt(self.teacher_path, m, self.meta(arch, len(ld.dataset))); print("saved", self.teacher_path)

    def check_run(self, cl):
        """The Mac's current run, checked against this device's settings before any long training."""
        st = cl.fl_status(); lab = self.a.lab
        if not st["run"] or not st["ready"]: raise SystemExit("The Mac has no federated run ready. On the Mac: python scripts/start_federated.py")
        if lab not in st["labs"]: raise SystemExit(f"{lab} is not in run '{st['run']}' (labs: {st['labs']})")
        want = self.dev.get("students")
        if want and set(want) != set(st["archs"]): print(f"[{lab}] note: the Mac's run trains {st['archs']}, devices.yaml says {want}; following the Mac")
        return st

    def federate(self):
        a, lab, s1 = self.a, self.a.lab, self.ex["stage1"]["distill"]; cl = self.client(); st = self.check_run(cl); run, rounds, archs = st["run"], st["rounds"], st["archs"]
        teacher, _ = self.load_teacher(); ld = self.loader(self.data, True); n = len(ld.dataset); prior = self.prior(ld); val = self.loader(self.val) if self.val else None
        log = f"{self.R}/results/{lab}_federated_{run}.csv"; os.makedirs(os.path.dirname(log), exist_ok=True); fresh = not os.path.exists(log)
        def record(**row):
            nonlocal fresh
            with open(log, "a", newline="") as f:
                w = csv.DictWriter(f, ["arch", "round", "kd", "feat", "anchor", "global_val_acc_before", "seconds", "uploaded_bytes"])
                if fresh: w.writeheader(); fresh = False
                w.writerow(row)
        def get_global(arch, r):
            ck = unpack(cl.fl_global(run, arch, r))
            if (ck["arch"], ck["d"], ck["anchor_hash"], ck["class_hash"]) != (arch, self.d, self.ah, self.ch): raise SystemExit("The Mac uses other anchors or classes. configs/ must be the same on every device.")
            m = self.build(arch); m.load_state_dict(ck["state"]); return m.to(self.device), ck
        score = lambda m: round(evaluate_anchor_acc(m, val, self.A, self.device), 4) if val else ""
        print(f"[{lab}] run '{run}': {rounds} rounds for {' and '.join(archs)}, {n} photos, device {self.device}", flush=True); waiting = lost = None
        while True:
            try:
                st = cl.fl_status()
                if st["run"] != run: raise SystemExit(f"Run '{run}' was replaced by '{st['run']}'. Start this command again.")
                if st["done"]: break
                todo = [x for x in archs if not st["families"][x]["done"] and lab not in st["families"][x]["received"]]
                if not todo:                                   # both students are in: wait for the other lab
                    missing = sorted({l for f in st["families"].values() if not f["done"] for l in st["labs"] if l not in f["received"]})
                    if waiting != missing: print(f"[{lab}] waiting for {', '.join(missing)}", flush=True); waiting = missing
                    time.sleep(a.poll); continue
                waiting = None; arch = min(todo, key=lambda x: st["families"][x]["next_round"]); r = st["families"][arch]["next_round"]; t = time.time()
                stu, _ = get_global(arch, r - 1); acc = score(stu)
                torch.manual_seed(1000 * r + sum(map(ord, lab + arch))); opt = torch.optim.AdamW(stu.parameters(), lr=st["lr"] if r <= 0.75 * rounds else st["lr_final"])
                for _ in range(st["local_epochs"]): l = distill_epoch(teacher, stu, ld, self.A, opt, self.device, s1["alpha"], s1["beta"], s1["gamma"], s1["T"], amp=self.device == "cuda", prior=prior)
                blob = pack(stu.state_dict(), **self.meta(arch, n)); lost = self.send(cl, run, arch, r, blob)
                record(arch=arch, round=r, kd=round(l["kd"], 4), feat=round(l["feat"], 4), anchor=round(l["anchor"], 4), global_val_acc_before=acc, seconds=round(time.time() - t), uploaded_bytes=len(blob))
                print(f"[{lab}] round {r}/{rounds} {arch}: kd {l['kd']:.3f} feat {l['feat']:.3f} anchor {l['anchor']:.3f}" + (f" | global before this round: {100*acc:.1f}% val" if val else "") + f" | {time.time()-t:.0f} s, sent {len(blob)/1e6:.1f} MB", flush=True)
                del stu, opt
            except (requests.ConnectionError, requests.Timeout) as e:
                print(f"[{lab}] can't reach the Mac ({type(e).__name__}), trying again in 10 s", flush=True); time.sleep(10)
        for arch in archs:
            m, ck = get_global(arch, rounds); p = f"{self.R}/checkpoints/global_{arch}.pt"; save_ckpt(p, m, {k: v for k, v in ck.items() if k != "state"})
            print(f"[{lab}] final global {arch}" + (f": {100*score(m):.1f}% on {lab}'s validation photos" if val else "") + f" -> {p}")
        print(f"[{lab}] round log: {log}")

    def send(self, cl, run, arch, r, blob, tries=60):
        """Upload one update; a Wi-Fi drop must not waste a finished epoch."""
        for i in range(tries):
            try: return cl.fl_update(run, arch, r, blob)
            except (requests.ConnectionError, requests.Timeout) as e:
                print(f"[{self.a.lab}] upload failed ({type(e).__name__}), trying again in 10 s", flush=True); time.sleep(10)
                try: f = cl.fl_status()["families"].get(arch, {})            # it may have arrived although the reply got lost
                except requests.RequestException: continue
                if (f.get("global_round") or 0) >= r or (f.get("next_round") == r and self.a.lab in f["received"]): return None
        raise SystemExit("The Mac stayed unreachable. Run the same command with 'federate' to continue from this round.")

    def embed(self):
        m, ck = self.load_teacher(); X, y = embed(m, self.loader(self.data), self.device)
        os.makedirs(os.path.dirname(os.path.abspath(self.emb_path)), exist_ok=True); np.savez(self.emb_path, X=X, y=y, arch=ck["arch"]); print("saved", self.emb_path, X.shape)

    def packet(self):
        z = np.load(self.emb_path); print(f"[{self.a.lab}] class packet:", self.client(str(z["arch"])).upload_packet(z["X"].astype(np.float64), z["y"], self.C, self.ex["bits_avg"], self.ex.get("version", "v1"), self.ah))

    def distill(self):
        """One-shot baseline: one long local distillation, averaged once by scripts/aggregate_students.py."""
        a, s1 = self.a, self.ex["stage1"]["distill"]; teacher, _ = self.load_teacher(); ld = self.loader(self.data, True)
        for arch in [a.arch] if a.arch else self.dev.get("students", ["mobilenet_v2"]):
            torch.manual_seed(self.ex.get("student_init_seed", 0)); stu = EmbedNet(arch, self.d, a.pretrained, self.ex["scale"]).to(self.device); opt = torch.optim.AdamW(stu.parameters(), lr=a.lr or 1e-3)   # same start on every lab
            for ep in range(a.epochs or s1["epochs"]): print(f"[distill] {arch} epoch {ep+1} {distill_epoch(teacher, stu, ld, self.A, opt, self.device, s1['alpha'], s1['beta'], s1['gamma'], s1['T'], amp=self.device == 'cuda', prior=self.prior(ld))}", flush=True)
            out = a.out or f"{self.R}/checkpoints/{a.lab}_student_{arch}.pt"; save_ckpt(out, stu, self.meta(arch, len(ld.dataset))); print("saved", out)
            if a.upload: self.upload_model(out)

    def upload_model(self, path=None):
        path = path or self.a.ckpt; ck = torch.load(path, map_location="cpu", weights_only=True); print(self.client(ck["arch"]).upload_model(path, ck["n"], ck["arch"], ck["d"], ck["anchor_hash"], ck["class_hash"]))

    def all(self):
        self.check_run(self.client())                          # fail now, not after the teacher has trained for an hour
        if self.a.skip_teacher: print(f"[{self.a.lab}] keeping the teacher in {self.teacher_path}")
        else: self.teacher()
        self.federate(); self.embed(); self.packet(); print(f"[{self.a.lab}] all done")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "teacher", "federate", "embed", "packet", "distill", "upload-model"]); ap.add_argument("--lab", required=True)
    ap.add_argument("--data", help="labelled photos (default: devices.yaml)"); ap.add_argument("--val", help="labelled photos for reporting only"); ap.add_argument("--arch", help="teacher for all/teacher, student for distill"); ap.add_argument("--epochs", type=int, help="teacher epochs (distill: student epochs)")
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float); ap.add_argument("--pretrained", action="store_true", help="start the teacher from ImageNet weights"); ap.add_argument("--skip-teacher", action="store_true", help="all: reuse the saved teacher")
    ap.add_argument("--device", default="auto"); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--poll", type=float, default=3); ap.add_argument("--config"); ap.add_argument("--server"); ap.add_argument("--ckpt"); ap.add_argument("--emb"); ap.add_argument("--out"); ap.add_argument("--upload", action="store_true")
    a = ap.parse_args(argv); lab = Lab(a)
    try: getattr(lab, a.cmd.replace("-", "_"))()
    except requests.HTTPError as e: raise SystemExit(f"The Mac refused: {e}")
    except (requests.ConnectionError, requests.Timeout): raise SystemExit(f"Can't reach the Mac at {server_url(lab.ex, a.server)}. Is run_server.sh running, and is this device on the same Wi-Fi?")

if __name__ == "__main__": main()
