"""End-to-end over real HTTP with tiny models and generated images: 2 labs (teacher -> embed -> packet -> distill -> upload), FedAvg on the server, 1 farm (fetch -> AdaBN -> EM -> predict)."""
import json, os, subprocess, sys, time, shutil, numpy as np, requests, yaml
from PIL import Image
from fedsparc.common.anchors import etf_anchors, anchor_hash, class_hash
from fedsparc.devices import jetson_lab, raspberry_farm

def make_images(root, classes, per, seed):
    rng = np.random.default_rng(seed); cols = {c: np.random.default_rng(100 + i).integers(40, 215, 3) for i, c in enumerate(CLASSES)}
    for c in classes:
        os.makedirs(f"{root}/{c}", exist_ok=True)
        for k in range(per):
            a = np.clip(cols[c][None, None] + rng.normal(0, 25, (32, 32, 3)), 0, 255).astype(np.uint8); Image.fromarray(a).save(f"{root}/{c}/{k}.png")

CLASSES = ["c0", "c1", "c2", "c3", "c4", "c5"]

def test_full_flow(tmp_path):
    import torch; torch.manual_seed(int(os.environ.get('E2E_SEED', 0)))
    t = str(tmp_path); d = 16; C = len(CLASSES); json.dump({"classes": CLASSES}, open(f"{t}/cm.json", "w"))
    cfg = dict(class_mapping=f"{t}/cm.json", embedding_dim=d, anchor_seed=0, scale=16.0, student_init_seed=0, image_size=32, bits_avg=4, version="v1", server=dict(url="http://127.0.0.1:8124", key="k"),
               stage1=dict(teacher_epochs=25, distill=dict(epochs=40, alpha=1.0, beta=1.0, gamma=1.0, T=2.0)), stage3=dict(M=6, delta="auto", beta=20)); yaml.safe_dump(cfg, open(f"{t}/exp.yaml", "w"))
    make_images(f"{t}/lab1", CLASSES[:4], 30, 1); make_images(f"{t}/lab2", CLASSES[2:], 30, 2); make_images(f"{t}/farm/images", CLASSES[1:5], 20, 3); make_images(f"{t}/farm/labeled", CLASSES[1:5], 20, 4)
    env = {**os.environ, "FEDSPARC_DATA": f"{t}/srv", "FEDSPARC_KEY": "k"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "fedsparc.devices.server:app", "--port", "8124", "--log-level", "warning"], env=env)
    try:
        for _ in range(60):
            try: requests.get("http://127.0.0.1:8124/docs", timeout=1); break
            except Exception: time.sleep(0.2)
        A = etf_anchors(C, d, 0); H = {"X-Key": "k"}
        requests.post("http://127.0.0.1:8124/config", json=dict(C=C, d=d, anchor_hash=anchor_hash(A), class_hash=class_hash(CLASSES)), headers=H).raise_for_status()
        for lab in ("lab1", "lab2"):
            base = ["--lab", lab, "--config", f"{t}/exp.yaml", "--device", "cpu", "--workers", "0"]
            jetson_lab.main(["teacher", *base, "--data", f"{t}/{lab}", "--arch", "tinycnn", "--lr", "0.01", "--bs", "16"])
            jetson_lab.main(["embed", *base, "--data", f"{t}/{lab}", "--out", f"{t}/{lab}_emb.npz"])
            jetson_lab.main(["packet", *base, "--emb", f"{t}/{lab}_emb.npz", "--server", "http://127.0.0.1:8124"])
            jetson_lab.main(["distill", *base, "--data", f"{t}/{lab}", "--arch", "tinycnn", "--lr", "0.01", "--bs", "16", "--out", f"{t}/{lab}_stu.pt", "--upload", "--server", "http://127.0.0.1:8124"])
        r = requests.post("http://127.0.0.1:8124/model/aggregate", params=dict(arch="tinycnn"), headers=H); assert r.status_code == 200, r.text
        fb = ["--farm", "farm1", "--config", f"{t}/exp.yaml", "--device", "cpu", "--arch", "tinycnn", "--server", "http://127.0.0.1:8124", "--ckpt", f"{t}/farm.pt"]
        raspberry_farm.main(["fetch", *fb]); raspberry_farm.main(["run", *fb, "--images", f"{t}/farm/images", "--labels", f"{t}/farm/labeled"])
        rep = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "farm1_report.json")))
        assert rep["mode"] == "HPDA" and len(rep["labs"]) == 2 and rep["labeled_accuracy"] > 0.8, rep
        st = requests.get("http://127.0.0.1:8124/status", headers=H).json(); assert st["active_labs"] == 2
        # a packet from a lab with different anchors is rejected
        from fedsparc.stage2.packets import make_packet
        bad = make_packet(np.random.randn(10, d), np.zeros(10, int), C, np.full(C, 4), version="v1", anchor_hash="deadbeef0000")
        assert requests.post("http://127.0.0.1:8124/packet", params=dict(lab="evil"), data=bad, headers=H).status_code == 409
    finally:
        p.terminate()
        for f in ("lab1_teacher.pt", "lab2_teacher.pt"): 
            q = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints", f); os.path.exists(q) and os.remove(q)
