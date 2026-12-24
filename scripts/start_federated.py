"""Run on the MAC, while scripts/run_server.sh is running in another terminal.
  python scripts/start_federated.py              # start a run: pins classes/anchors, creates the round-0 V2 and V3-Small models
  python scripts/start_federated.py --status     # how far is it?
  python scripts/start_federated.py --restart    # abandon an unfinished run and start again
Settings come from `federated:` in configs/experiment.yaml and `students:` in configs/devices.yaml."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import requests, torch
from fedsparc.common.anchors import anchor_hash, class_hash, etf_anchors
from fedsparc.common.config import load_class_names, load_yaml, repo_root, server_key
from fedsparc.common.models import EmbedNet, count_params
from fedsparc.communication.api import Client
from fedsparc.stage1.federation import pack

def show(st):
    if not st["run"]: print("No federated run yet."); return
    print(f"run '{st['run']}' | labs {', '.join(st['labs'])}, weighted {st.get('weighting', 'photos')} | {'finished' if st['done'] else 'running'}")
    for a, f in st["families"].items():
        wait = "" if f["done"] else f" | round {f['next_round']}: have {f['received'] or 'nothing'}, waiting for {[l for l in st['labs'] if l not in f['received']]}"
        print(f"  {a:20s} {f['global_round']}/{st['rounds']} rounds averaged | {f['uploaded_bytes']/1e6:.1f} MB received{wait}")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8000"); ap.add_argument("--config"); ap.add_argument("--run"); ap.add_argument("--rounds", type=int); ap.add_argument("--archs", nargs="+")
    ap.add_argument("--weighting", choices=["equal", "photos", "sqrt"]); ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--restart", action="store_true"); ap.add_argument("--status", action="store_true"); a = ap.parse_args(argv)
    R = repo_root(); ex = load_yaml(a.config or f"{R}/configs/experiment.yaml"); f = ex["federated"]
    try:
        cl = Client(a.server, "mac", "server", server_key(ex), hw="MacBook")
        if a.status: show(cl.fl_status()); return
        archs = a.archs
        if not archs:
            devs = load_yaml(f"{R}/configs/devices.yaml")["devices"]; lists = {l: devs[l]["students"] for l in f["labs"]}; archs = lists[f["labs"][0]]
            if any(set(x) != set(archs) for x in lists.values()): raise SystemExit(f"Every lab must train the same students, or there is nothing to average: {lists}")
        names = load_class_names(os.path.join(R, ex["class_mapping"])); d = ex["embedding_dim"]; A = etf_anchors(len(names), d, ex["anchor_seed"]); ah, ch = anchor_hash(A), class_hash(names); pre = f.get("pretrained", True) and not a.no_pretrained
        blobs = {}
        for arch in archs:                                     # build first: a failed weight download must not leave a half-made run
            torch.manual_seed(ex.get("student_init_seed", 0)); m = EmbedNet(arch, d, pre, ex["scale"]); blobs[arch] = pack(m.state_dict(), arch=arch, d=d, anchor_hash=ah, class_hash=ch, n=0)
            print(f"{arch}: {count_params(m)/1e6:.1f} M parameters, {'ImageNet weights' if pre else 'random weights'}, {len(blobs[arch])/1e6:.1f} MB per transfer")
        cfg = cl.fl_start(run=a.run or time.strftime("run_%Y%m%d_%H%M%S"), labs=f["labs"], archs=archs, rounds=a.rounds or f["rounds"], local_epochs=f["local_epochs"], lr=f["lr"], lr_final=f["lr_final"], weighting=a.weighting or f.get("weighting", "photos"), restart=a.restart)
        cl._post("/config", json=dict(C=len(names), d=d, anchor_hash=ah, class_hash=ch))
        for arch, b in blobs.items(): cl.fl_init(cfg["run"], arch, b)
    except requests.HTTPError as e: raise SystemExit(f"The server refused: {e}")
    except (requests.ConnectionError, requests.Timeout): raise SystemExit(f"No server at {a.server}. Start scripts/run_server.sh in another terminal first.")
    show(cl.fl_status()); print("Ready. Now start scripts/train_lab1.py and scripts/train_lab2.py on the Jetsons.")

if __name__ == "__main__": main()
