"""FedAvg per architecture family. Server-side:  python scripts/aggregate_students.py --server http://MAC:8000 --arch mobilenet_v2
Offline (checkpoint files):  python scripts/aggregate_students.py --ckpts a.pt b.pt --out checkpoints/global_mobilenet_v2.pt"""
import argparse, os, sys, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.stage1.aggregation import fedavg
ap = argparse.ArgumentParser(); ap.add_argument("--server"); ap.add_argument("--key", default="change-me"); ap.add_argument("--arch"); ap.add_argument("--ckpts", nargs="*"); ap.add_argument("--out"); a = ap.parse_args()
if a.server:
    from fedsparc.communication.api import Client; print(Client(a.server, "aggregator", "lab", a.key).aggregate(a.arch))
else:
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.ckpts]; st, rep = fedavg(cks); torch.save(dict(state=st, **rep), a.out); print("saved", a.out, rep)
