"""Federated rounds: two architecture families, two labs, over the real server app."""
import copy, json, os, subprocess, sys, time, numpy as np, pytest, requests, sqlite3, threading, torch, yaml
from fedsparc.common.models import EmbedNet
from fedsparc.stage1.aggregation import AggregationError
from fedsparc.stage1.federation import RoundManager, pack, unpack

META = dict(d=16, anchor_hash="a", class_hash="c"); FAMS = ["mobilenet_v2", "mobilenet_v3_small"]

def model(arch, seed): torch.manual_seed(seed); return EmbedNet(arch, 16).state_dict()
def blob(arch, state, n=10, **kw): return pack(state, **{**META, "arch": arch, "n": n, **kw})
def manager(tmp, name="s"): return RoundManager(sqlite3.connect(f"{tmp}/{name}.db", check_same_thread=False), threading.RLock(), str(tmp))

@pytest.fixture
def m(tmp_path):
    m = manager(tmp_path); m.start("r1", ["lab1", "lab2"], FAMS, 2)
    for a in FAMS: m.init_global("r1", a, blob(a, model(a, 0), 0), {"anchor_hash": "a", "class_hash": "c"})
    return m

def test_families_average_separately_and_by_photo_count(m):
    ups = {a: (model(a, 1), model(a, 2)) for a in FAMS}
    for a in FAMS: assert m.receive("r1", a, 1, "lab1", blob(a, ups[a][0], 30))["waiting_for"] == ["lab2"]
    assert m.receive("r1", FAMS[0], 1, "lab2", blob(FAMS[0], ups[FAMS[0]][1], 10))["aggregated"]
    f = m.status()["families"]; assert f[FAMS[0]]["global_round"] == 1 and f[FAMS[1]]["global_round"] == 0          # V2 moves on without V3
    assert m.receive("r1", FAMS[1], 1, "lab2", blob(FAMS[1], ups[FAMS[1]][1], 10))["aggregated"]
    for a in FAMS:
        g = unpack(m.global_blob("r1", a, 1)); assert g["arch"] == a and g["n"] == 40
        for k, v in g["state"].items():
            if v.dtype.is_floating_point: assert torch.allclose(v, 0.75 * ups[a][0][k] + 0.25 * ups[a][1][k], atol=1e-6)

def test_refuses_what_does_not_fit(m):
    a, b = FAMS; good = model(a, 1); bad = lambda **ch: {**good, **ch}; k = "proj.weight"
    for arch, state, kw, why in [(a, model(b, 1), {"tag": b}, "mismatch in arch"), (a, model(b, 1), {}, "parameter names"), (a, bad(**{k: good[k][:, :5]}), {}, "shape"), (a, bad(**{k: good[k] * float("nan")}), {}, "NaN"),
                                 (a, bad(**{k: good[k].half()}), {}, "dtype"), (a, good, {"anchor_hash": "z"}, "anchor_hash"), (a, good, {"n": 0}, "n > 0")]:
        with pytest.raises(AggregationError, match=why): m.receive("r1", arch, 1, "lab1", blob(kw.pop("tag", a), state, **kw))
    for args, why in [(("r1", a, 2, "lab1"), "round 1"), (("r1", a, 1, "lab9"), "not in this run"), (("old", a, 1, "lab1"), "replaced"), (("r1", "resnet18", 1, "lab1"), "not part")]:
        with pytest.raises(AggregationError, match=why): m.receive(*args, blob(a, good))
    with pytest.raises(AggregationError, match="unreadable"): m.receive("r1", a, 1, "lab1", b"junk")
    assert m.status()["families"][a]["received"] == []

def test_resend_counts_once_restart_resumes_and_run_ends(m, tmp_path):
    a = FAMS[0]; s = model(a, 1); m.receive("r1", a, 1, "lab1", blob(a, model(a, 5))); m.receive("r1", a, 1, "lab1", blob(a, s))
    m2 = manager(tmp_path); assert m2.status()["families"][a]["received"] == ["lab1"]                                  # new server process, same files
    m2.receive("r1", a, 1, "lab2", blob(a, s)); assert torch.allclose(unpack(m2.global_blob("r1", a, 1))["state"]["proj.weight"], s["proj.weight"])
    with pytest.raises(AggregationError, match="still going"): m2.start("r2", ["lab1"], FAMS, 1)
    for l in ("lab1", "lab2"): m2.receive("r1", a, 2, l, blob(a, s))
    with pytest.raises(AggregationError, match="finished"): m2.receive("r1", a, 3, "lab1", blob(a, s))
    m2.start("r2", ["lab1"], FAMS, 1, restart=True); assert m2.status()["run"] == "r2"

def test_crash_between_last_upload_and_average(m, tmp_path):
    a = FAMS[0]; m._close_round = lambda *x: False
    for l in ("lab1", "lab2"): m.receive("r1", a, 1, l, blob(a, model(a, 1)))
    assert manager(tmp_path).status()["families"][a]["global_round"] == 1

def test_two_jetsons_two_students_one_mac(tmp_path):
    """The real commands as separate processes: server, start_federated, both train_labN scripts at once, then both farms."""
    from test_e2e_devices import make_images, CLASSES
    t = str(tmp_path); root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); repo = f"{t}/repo"; port = 8125; url = f"http://127.0.0.1:{port}"
    import shutil; shutil.copytree(root, repo, ignore=shutil.ignore_patterns("datasets", "checkpoints", "results", ".git", ".venv", "fedsparc_data", "__pycache__", ".pytest_cache")); os.makedirs(f"{repo}/checkpoints")
    json.dump({"classes": CLASSES}, open(f"{repo}/configs/class_mapping.json", "w")); p = f"{repo}/configs/experiment.yaml"; ex = yaml.safe_load(open(p))
    ex.update(embedding_dim=16, image_size=32, class_mapping="configs/class_mapping.json"); ex["server"] = dict(url=url, key="k"); ex["federated"].update(rounds=3, pretrained=False); yaml.safe_dump(ex, open(p, "w"))
    D = f"{repo}/datasets/field"; make_images(f"{D}/lab1", CLASSES[:4], 30, 1); make_images(f"{D}/lab2", CLASSES[2:], 30, 2); make_images(f"{D}/lab1_val", CLASSES[:4], 5, 5)
    for i, f in enumerate(("farm1", "farm2")): make_images(f"{D}/{f}/images", CLASSES[1:5], 10, 3 + i)
    env = {**os.environ, "FEDSPARC_DATA": f"{t}/srv", "FEDSPARC_KEY": "k", "OMP_NUM_THREADS": "1"}; py = sys.executable
    run = lambda *c: subprocess.run([py, *c], cwd=repo, env=env, capture_output=True, text=True, timeout=600)
    srv = subprocess.Popen([py, "-m", "uvicorn", "fedsparc.devices.server:app", "--port", str(port), "--log-level", "warning"], cwd=repo, env=env)
    try:
        for _ in range(100):
            try: requests.get(url + "/docs", timeout=1); break
            except Exception: time.sleep(0.2)
        early = run("scripts/train_lab1.py", "--device", "cpu"); assert early.returncode and "start_federated" in early.stderr      # clear message, before any training
        s = run("scripts/start_federated.py", "--server", url); assert s.returncode == 0, s.stderr
        labs = [subprocess.Popen([py, f"scripts/train_lab{i}.py", "--device", "cpu", "--workers", "0", "--poll", "0.2", "--epochs", "1"], cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in (1, 2)]
        out = [l.communicate(timeout=900)[0] for l in labs]; assert all(l.returncode == 0 for l in labs), "\n".join(out)
        assert "teacher resnet18" in out[0] and "teacher resnet50" in out[1]
        st = requests.get(url + "/fl/status", headers={"X-Key": "k"}).json(); assert st["done"] and set(st["families"]) == set(FAMS) and all(f["global_round"] == 3 for f in st["families"].values())
        for f, arch in (("farm1", "mobilenet_v3_small"), ("farm2", "mobilenet_v2")):
            for c in ("fetch", "run"): r = run("-m", "fedsparc.devices.raspberry_farm", c, "--farm", f, "--device", "cpu"); assert r.returncode == 0, r.stdout + r.stderr
            rep = json.load(open(f"{repo}/results/{f}_report.json")); assert rep["arch"] == arch and rep["labs"] == ["lab1", "lab2"]
    finally: srv.terminate(); srv.wait()
