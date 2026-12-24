"""Synchronous federated averaging, server side. State lives in SQLite + files, so a restarted server continues where it stopped.

One run has several architecture families (e.g. mobilenet_v2, mobilenet_v3_small). Each family has its OWN round counter, updates and global
model, and weights never cross families. For every family:
  round 0      the initial global model (scripts/start_federated.py)
  round r      every lab downloads global r-1, trains it on its private photos and uploads; the LAST upload triggers FedAvg -> global r
How much each lab counts is set by `weighting` (equal, photos or sqrt). An update is refused unless it fits the global model exactly (see check_update)."""
import io, json, os, re, time
import torch
from .aggregation import AggregationError, check_update, fedavg, lab_weights

META = ("arch", "d", "anchor_hash", "class_hash")

def pack(state, **meta):
    b = io.BytesIO(); torch.save(dict(state={k: v.detach().cpu() for k, v in state.items()}, **meta), b); return b.getvalue()

def unpack(blob):
    """weights_only=True: a checkpoint from the network may hold tensors and plain values, never code."""
    try: ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    except Exception as e: raise AggregationError(f"unreadable checkpoint: {type(e).__name__}")
    if not isinstance(ck, dict) or not isinstance(ck.get("state"), dict) or any(k not in ck for k in META): raise AggregationError("checkpoint needs state, arch, d, anchor_hash and class_hash")
    return ck

class RoundManager:
    def __init__(self, db, lock, data):
        self.db, self.lock, self.dir, self.models = db, lock, f"{data}/fl", f"{data}/models"; os.makedirs(self.dir, exist_ok=True); os.makedirs(self.models, exist_ok=True)
        with lock:
            db.executescript("""CREATE TABLE IF NOT EXISTS fl_runs(id INTEGER PRIMARY KEY AUTOINCREMENT, run TEXT UNIQUE, cfg TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS fl_updates(run TEXT, arch TEXT, round INT, lab TEXT, n INT, bytes INT, ts REAL, PRIMARY KEY(run,arch,round,lab));
CREATE TABLE IF NOT EXISTS fl_globals(run TEXT, arch TEXT, round INT, n INT, contributors INT, ts REAL, PRIMARY KEY(run,arch,round));""")
            cfg = self._cfg()
            for arch in (cfg["archs"] if cfg else []): self._close_round(cfg, arch)      # server died between the last upload and the average

    # ---- helpers (call with the lock held) ----
    def _cfg(self):
        r = self.db.execute("SELECT cfg FROM fl_runs ORDER BY id DESC LIMIT 1").fetchone(); return json.loads(r[0]) if r else None
    def _last(self, run, arch): return self.db.execute("SELECT MAX(round) FROM fl_globals WHERE run=? AND arch=?", (run, arch)).fetchone()[0]
    def _received(self, run, arch, rnd): return [r[0] for r in self.db.execute("SELECT lab FROM fl_updates WHERE run=? AND arch=? AND round=? ORDER BY lab", (run, arch, rnd))]
    def _path(self, run, arch, rnd, who): return f"{self.dir}/{run}/{arch}/r{rnd:03d}_{who}.pt"
    def _write(self, path, blob):
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
        with open(tmp, "wb") as f: f.write(blob)
        os.replace(tmp, path)                                  # readers see the old file or the new one, never half of one
    def _read(self, path):
        with open(path, "rb") as f: return f.read()
    def _need(self, run, arch):
        cfg = self._cfg()
        if not cfg: raise AggregationError("no federated run yet: run scripts/start_federated.py on the Mac")
        if run != cfg["run"]: raise AggregationError(f"run '{run}' was replaced by '{cfg['run']}': restart this lab")
        if arch not in cfg["archs"]: raise AggregationError(f"{arch} is not part of this run ({cfg['archs']})")
        return cfg
    def _finished(self, cfg): return all((self._last(cfg["run"], a) or 0) >= cfg["rounds"] for a in cfg["archs"])

    # ---- API ----
    def start(self, run, labs, archs, rounds, local_epochs=1, lr=1e-3, lr_final=3e-4, weighting="photos", restart=False):
        lab_weights([1], weighting)                            # refuses an unknown name before the run starts
        for x in [run, *labs, *archs]:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", x): raise AggregationError(f"bad name {x!r}: use letters, digits, _ and -")
        if not labs or not archs or rounds < 1 or local_epochs < 1 or len(set(labs)) < len(labs) or len(set(archs)) < len(archs): raise AggregationError("need at least one lab, one architecture, one round and one local epoch, without repeats")
        with self.lock:
            old = self._cfg()
            if old and not self._finished(old) and not restart: raise AggregationError(f"run '{old['run']}' is still going; add --restart to abandon it")
            if self.db.execute("SELECT 1 FROM fl_runs WHERE run=?", (run,)).fetchone(): raise AggregationError(f"run name '{run}' was already used")
            cfg = dict(run=run, labs=labs, archs=archs, rounds=rounds, local_epochs=local_epochs, lr=lr, lr_final=lr_final, weighting=weighting)
            self.db.execute("INSERT INTO fl_runs(run,cfg,ts) VALUES(?,?,?)", (run, json.dumps(cfg), time.time())); self.db.commit(); return cfg

    def init_global(self, run, arch, blob, pins):
        ck = unpack(blob)
        for k, v in pins.items():
            if v and ck[k] != v: raise AggregationError(f"{k} mismatch: {ck[k]} vs server {v}")
        if ck["arch"] != arch: raise AggregationError(f"checkpoint is {ck['arch']}, not {arch}")
        with self.lock:
            self._need(run, arch)
            if self._last(run, arch) is not None: raise AggregationError(f"{arch} already has an initial model")
            self._write(self._path(run, arch, 0, "global"), blob); self.db.execute("INSERT INTO fl_globals VALUES(?,?,0,0,0,?)", (run, arch, time.time())); self.db.commit()
        return {"ok": True}

    def receive(self, run, arch, rnd, lab, blob):
        ck = unpack(blob)
        with self.lock:
            cfg = self._need(run, arch); last = self._last(run, arch)
            if lab not in cfg["labs"]: raise AggregationError(f"{lab} is not in this run's labs {cfg['labs']}")
            if last is None: raise AggregationError(f"{arch} has no initial model yet")
            if last >= cfg["rounds"]: raise AggregationError(f"{arch} is finished ({cfg['rounds']} rounds)")
            if rnd != last + 1: raise AggregationError(f"{arch} is at round {last + 1}, got an update for round {rnd}")
            ref = unpack(self._read(self._path(run, arch, last, "global")))
            for k in META:
                if ck[k] != ref[k]: raise AggregationError(f"mismatch in {k}: {ck[k]!r} vs {ref[k]!r}")
            n = ck.get("n")
            if type(n) is not int or n <= 0: raise AggregationError("every update needs n > 0 (its number of training photos)")
            check_update(ck["state"], ref["state"])
            self._write(self._path(run, arch, rnd, lab), blob)
            self.db.execute("INSERT OR REPLACE INTO fl_updates VALUES(?,?,?,?,?,?,?)", (run, arch, rnd, lab, n, len(blob), time.time())); self.db.commit()
            done = self._close_round(cfg, arch)
            return {"round": rnd, "aggregated": done, "waiting_for": [] if done else sorted(set(cfg["labs"]) - set(self._received(run, arch, rnd)))}

    def _close_round(self, cfg, arch):
        """FedAvg for ONE architecture, once every lab's update for its current round is in."""
        run, last = cfg["run"], self._last(cfg["run"], arch)
        if last is None or last >= cfg["rounds"] or not set(cfg["labs"]) <= set(self._received(run, arch, last + 1)): return False
        rnd = last + 1; paths = [self._path(run, arch, rnd, l) for l in cfg["labs"]]; state, rep = fedavg([unpack(self._read(p)) for p in paths], cfg.get("weighting", "photos"))
        blob = pack(state, **{k: rep[k] for k in META}, n=rep["n"], run=run, round=rnd, contributors=rep["contributors"])
        self._write(self._path(run, arch, rnd, "global"), blob)
        self._write(f"{self.models}/global__{arch}.pt", blob)  # the newest global is what the Pis fetch (/model/global)
        self.db.execute("INSERT INTO fl_globals VALUES(?,?,?,?,?,?)", (run, arch, rnd, rep["n"], rep["contributors"], time.time())); self.db.commit()
        for p in paths: os.remove(p)
        print(f"[server] {arch}: round {rnd}/{cfg['rounds']} averaged from {', '.join(cfg['labs'])} ({rep['n']} photos, weights {rep['weights']})", flush=True)
        return True

    def global_blob(self, run, arch, rnd):
        with self.lock:
            self._need(run, arch); p = self._path(run, arch, rnd, "global")
            if not os.path.exists(p): raise AggregationError(f"{arch} has no global model for round {rnd}")
            return self._read(p)

    def status(self):
        with self.lock:
            cfg = self._cfg()
            if not cfg: return {"run": None}
            fam = {}
            for a in cfg["archs"]:
                last = self._last(cfg["run"], a); done = last is not None and last >= cfg["rounds"]
                up = self.db.execute("SELECT COALESCE(SUM(bytes),0) FROM fl_updates WHERE run=? AND arch=?", (cfg["run"], a)).fetchone()[0]
                fam[a] = dict(global_round=last, next_round=None if last is None or done else last + 1, received=[] if last is None or done else self._received(cfg["run"], a, last + 1), done=done, uploaded_bytes=up)
            return {**cfg, "ready": all(f["global_round"] is not None for f in fam.values()), "done": all(f["done"] for f in fam.values()), "families": fam}
