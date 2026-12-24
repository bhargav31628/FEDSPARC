"""HTTP client used by labs (Jetson), farms (Raspberry Pi) and scripts. Only needs numpy + scipy + requests (+ torch for model transfer)."""
import io, numpy as np, requests
from ..stage2.packets import make_packet
from ..stage3.em import em, predict, mix_ll
from ..stage3.class_selection import select_classes

class Client:
    def __init__(self, server, name, role="lab", key="change-me", arch="", hw="", timeout=120):
        self.url, self.name, self.h, self.t = server.rstrip("/"), name, {"X-Key": key}, timeout
        self._post("/register", json=dict(name=name, role=role, arch=arch, hw=hw))
    def _send(self, method, p, **kw):
        r = requests.request(method, self.url + p, headers=self.h, timeout=self.t, **kw)
        if r.status_code >= 400:                               # show the server's reason, not only the status code
            try: why = r.json().get("detail", r.text)
            except ValueError: why = r.text
            raise requests.HTTPError(f"{r.status_code} from {p}: {why}", response=r)
        return r
    def _post(self, p, **kw): return self._send("POST", p, **kw)
    def _get(self, p, **kw): return self._send("GET", p, **kw)
    def status(self): return self._get("/status").json()
    def bitplan(self, C, bbar=4.0): return np.array(self._get("/bitplan", params=dict(C=C, bbar=bbar)).json()["bits"])
    def upload_packet(self, X, y, C, bbar=4.0, version="v1", anchor_hash="", rng=None):
        blob = make_packet(X, y, C, self.bitplan(C, bbar), rng, version, anchor_hash)
        return self._post("/packet", params=dict(lab=self.name, version=version), data=blob).json()
    def pull(self, version="v1", M=6, exclude=""):
        z = np.load(io.BytesIO(self._get("/pool", params=dict(version=version, M=M, exclude=exclude)).content))
        return dict(P=z["P"].astype(np.float64), avail=z["avail"], labs=[str(x) for x in z["labs"]], group_of=z["group_of"], mode=str(z["mode"]))
    def fit(self, Z, version="v1", M=6, post_demand=True, thr=0.0):
        """thr > 0: narrow down to the farm's own classes in steps, and predict only those (stage3/class_selection.py)."""
        pl = self.pull(version, M)
        if thr > 0: keep, pi, a, kap = select_classes(Z, pl["P"], pl["avail"], thr); pl["avail"] = pl["avail"] & keep[None]
        else: pi, a, kap = em(Z, pl["P"], pl["avail"])
        pl.update(pi=pi, a=a, kap=kap)
        if post_demand: self._post("/demand", json=dict(farm=self.name, pi=pi.tolist()))
        return pl
    def predict(self, m, Z): return predict(Z, m["P"], m["avail"], m["pi"], m["a"], m["kap"])
    def audit(self, Z, version="v1", M=6, zthr=1.0):
        """Leave-one-lab-out held-out likelihood check; votes to retract labs whose removal helps. Returns the server's reply per lab."""
        h = len(Z) // 2; fit, hold = Z[:h], Z[h:]; full = self.pull(version, M); out = {}
        pw, aw, kw = em(fit, full["P"], full["avail"]); llw = mix_ll(hold, full["P"], full["avail"], pw, aw, kw)
        for i, lab in enumerate(full["labs"]):
            try: o = self.pull(version, M, exclude=lab)
            except requests.HTTPError: continue
            po, ao, ko = em(fit, o["P"], o["avail"]); dd = mix_ll(hold, o["P"], o["avail"], po, ao, ko) - llw
            w = float(pw[full["avail"][full["group_of"][i]]].sum())
            if w < 0.02: continue
            out[lab] = self._post("/vote", json=dict(farm=self.name, lab=lab, weight=w, retract=bool(dd.mean() > zthr * (dd.std() / np.sqrt(len(dd)) + 1e-9)))).json()
        return out
    def retract(self, lab): return self._post("/retract", json=dict(lab=lab)).json()
    def restore(self, lab): return self._post("/restore", json=dict(lab=lab)).json()
    # ---- Stage 1 model registry (needs torch) ----
    def upload_model(self, path, n, arch, d, anchor_hash, class_hash):
        return self._post("/model/upload", params=dict(lab=self.name, arch=arch, n=n, d=d, anchor_hash=anchor_hash, class_hash=class_hash), data=open(path, "rb").read()).json()
    def aggregate(self, arch): return self._post("/model/aggregate", params=dict(arch=arch)).json()
    # ---- federated rounds (Mac = server, Jetsons = clients) ----
    def fl_start(self, **cfg): return self._post("/fl/start", json=cfg).json()
    def fl_init(self, run, arch, blob): return self._post("/fl/init", params=dict(run=run, arch=arch), data=blob).json()
    def fl_status(self): return self._get("/fl/status").json()
    def fl_global(self, run, arch, round): return self._get("/fl/global", params=dict(run=run, arch=arch, round=round)).content
    def fl_update(self, run, arch, round, blob): return self._post("/fl/update", params=dict(run=run, arch=arch, round=round, lab=self.name), data=blob).json()
    def download_model(self, arch, path):
        open(path, "wb").write(self._get("/model/global", params=dict(arch=arch)).content); return path
