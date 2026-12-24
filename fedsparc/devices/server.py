"""FedSPARC central server (runs on the MacBook).   uvicorn fedsparc.devices.server:app --host 0.0.0.0 --port 8000
State is kept in $FEDSPARC_DATA (default ./fedsparc_data): packets as files, ledger + votes in sqlite, Stage-1 models as files. Restart-safe."""
import io, os, sqlite3, time, threading
import numpy as np
from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, Header, HTTPException, Request, Response
from .. import N_THR
from ..communication.schemas import Register, ServerConfig, Retract, Vote, Demand, FedStart
from ..stage2.packets import read_packet, read_header
from ..stage2.grouping import group, pool
from ..stage2.quantization import allocate, demand_floor

DATA = os.environ.get("FEDSPARC_DATA", "fedsparc_data"); KEY = os.environ.get("FEDSPARC_KEY", "change-me"); MIN_VOTES = int(os.environ.get("FEDSPARC_MIN_VOTES", "2"))
os.makedirs(f"{DATA}/packets", exist_ok=True); os.makedirs(f"{DATA}/models", exist_ok=True); lock = threading.RLock()
db = sqlite3.connect(f"{DATA}/ledger.db", check_same_thread=False)
db.executescript("""CREATE TABLE IF NOT EXISTS nodes(name TEXT PRIMARY KEY, role TEXT, arch TEXT, hw TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS ledger(lab TEXT, cls INT, version TEXT, n INT, bits INT, status TEXT DEFAULT 'active', ts REAL, PRIMARY KEY(lab,cls,version));
CREATE TABLE IF NOT EXISTS labs(lab TEXT, version TEXT, status TEXT DEFAULT 'active', bytes INT, ts REAL, PRIMARY KEY(lab,version));
CREATE TABLE IF NOT EXISTS demand(farm TEXT PRIMARY KEY, pi BLOB, ts REAL);
CREATE TABLE IF NOT EXISTS votes(farm TEXT, lab TEXT, weight REAL, retract INT, ts REAL, PRIMARY KEY(farm,lab));
CREATE TABLE IF NOT EXISTS models(lab TEXT, arch TEXT, n INT, d INT, anchor_hash TEXT, class_hash TEXT, path TEXT, ts REAL, PRIMARY KEY(lab,arch));
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);""")
app = FastAPI(title="FedSPARC server")

def auth(k):
    if k != KEY: raise HTTPException(401, "bad key")
def kv(k, v=None):
    with lock:
        if v is not None: db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (k, v)); db.commit(); return v
        r = db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone(); return r[0] if r else None
def npz(**kw): b = io.BytesIO(); np.savez_compressed(b, **kw); return Response(b.getvalue(), media_type="application/octet-stream")
def set_status(lab, st):
    with lock: db.execute("UPDATE labs SET status=? WHERE lab=?", (st, lab)); db.execute("UPDATE ledger SET status=? WHERE lab=?", (st, lab)); db.commit()

@app.post("/register")
def register(b: Register, x_key: str = Header("")):
    auth(x_key)
    with lock: db.execute("INSERT OR REPLACE INTO nodes VALUES(?,?,?,?,?)", (b.name, b.role, b.arch, b.hw, time.time())); db.commit()
    return {"ok": True, "N_THR": N_THR}

@app.post("/config")
def config(b: ServerConfig, x_key: str = Header("")):
    """Pin the shared geometry: packets/models whose anchor_hash or class_hash differ are rejected (encoder-version tagging)."""
    auth(x_key); [kv(k, str(v)) for k, v in b.model_dump().items()]; return {"ok": True}

@app.post("/packet")
async def packet(request: Request, lab: str, version: str = "v1", x_key: str = Header("")):
    auth(x_key); blob = await request.body(); h = read_header(blob); pin = kv("anchor_hash")
    if pin and h["anchor_hash"] and h["anchor_hash"] != pin: raise HTTPException(409, f"anchor_hash mismatch: packet {h['anchor_hash']} vs server {pin}")
    if kv("C") and h["C"] != int(kv("C")): raise HTTPException(409, f"class count mismatch: packet {h['C']} vs server {kv('C')}")
    S, n, d, C = read_packet(blob)
    with lock:
        open(f"{DATA}/packets/{lab}__{version}.npz", "wb").write(blob); db.execute("DELETE FROM ledger WHERE lab=? AND version=?", (lab, version))
        db.executemany("INSERT INTO ledger VALUES(?,?,?,?,?, 'active', ?)", [(lab, c, version, k, b, time.time()) for c, k, b in zip(h["classes"], h["counts"], h["bits"])])
        db.execute("INSERT OR REPLACE INTO labs VALUES(?,?, 'active', ?, ?)", (lab, version, len(blob), time.time())); db.commit()
    return {"ok": True, "bytes": len(blob), "classes": int((n > 0).sum()), "samples": int(n.sum())}

def active(version):
    labs = [r[0] for r in db.execute("SELECT lab FROM labs WHERE version=? AND status='active' ORDER BY lab", (version,))]
    return [(l, *read_packet(open(f"{DATA}/packets/{l}__{version}.npz", "rb").read())[:2]) for l in labs]

@app.get("/pool")
def get_pool(version: str = "v1", M: int = 6, exclude: str = "", x_key: str = Header("")):
    """Pooled class prototypes. Active labs < N_THR -> one group per lab (HPDA mode); otherwise <= M groups + a quarantine group."""
    auth(x_key); ex = set(filter(None, exclude.split(",")))
    with lock: items = [t for t in active(version) if t[0] not in ex]
    if not items: raise HTTPException(404, "no active packets")
    labs = [t[0] for t in items]; S = np.stack([t[1] for t in items]); n = np.stack([t[2] for t in items]); N = len(labs)
    mode = "HPDA" if N < N_THR else "GROUP"; lab = np.arange(N) if mode == "HPDA" else group(S, n, M); P, av, nk = pool(S, n, lab)
    return npz(P=P.astype(np.float16), avail=av, nk=nk, labs=np.array(labs), group_of=lab, mode=np.array(mode))

@app.post("/retract")
def retract(b: Retract, x_key: str = Header("")): auth(x_key); set_status(b.lab, "retracted"); return {"ok": True}
@app.post("/restore")
def restore(b: Retract, x_key: str = Header("")): auth(x_key); set_status(b.lab, "active"); return {"ok": True}

@app.post("/vote")
def vote(b: Vote, x_key: str = Header("")):
    auth(x_key)
    with lock:
        db.execute("INSERT OR REPLACE INTO votes VALUES(?,?,?,?,?)", (b.farm, b.lab, b.weight, int(b.retract), time.time())); db.commit()
        rows = db.execute("SELECT weight, retract FROM votes WHERE lab=?", (b.lab,)).fetchall(); w = sum(r[0] for r in rows); r = sum(r[0] for r in rows if r[1])
    done = w > 0 and r > 0.5 * w and len(rows) >= MIN_VOTES
    if done: set_status(b.lab, "retracted")
    return {"retracted": bool(done), "votes": len(rows)}

@app.post("/demand")
def demand(b: Demand, x_key: str = Header("")):
    auth(x_key)
    with lock: db.execute("INSERT OR REPLACE INTO demand VALUES(?,?,?)", (b.farm, np.array(b.pi, np.float64).tobytes(), time.time())); db.commit()
    return {"ok": True}

@app.get("/bitplan")
def bitplan(C: int, bbar: float = 4.0, x_key: str = Header("")):
    """Reverse water-filling from the farms' reported class demand (uniform until a farm reports)."""
    auth(x_key)
    with lock: rows = [np.frombuffer(r[0]) for r in db.execute("SELECT pi FROM demand")]
    rho = np.mean(rows, 0) if rows and all(len(r) == C for r in rows) else np.full(C, 1.0 / C)
    return {"bits": allocate(demand_floor(rho), bbar).tolist(), "farms_reporting": len(rows)}

@app.get("/status")
def status(x_key: str = Header("")):
    auth(x_key)
    with lock:
        labs = db.execute("SELECT lab,version,status,bytes FROM labs").fetchall(); nodes = db.execute("SELECT name,role,arch,hw FROM nodes").fetchall()
        models = db.execute("SELECT lab,arch,n FROM models").fetchall()
    na = sum(1 for l in labs if l[2] == "active")
    return {"nodes": nodes, "labs": labs, "models": models, "active_labs": na, "mode_now": "HPDA" if na < N_THR else "GROUP", "N_THR": N_THR, "stored_bytes": sum(l[3] for l in labs),
            "anchor_hash": kv("anchor_hash"), "C": kv("C")}

@app.get("/ledger")
def ledger(lab: str = "", x_key: str = Header("")):
    auth(x_key)
    with lock: return {"rows": db.execute("SELECT * FROM ledger WHERE lab=? OR ?=''", (lab, lab)).fetchall()}

# ---------------- Stage 1 model registry: upload student weights, FedAvg per architecture, download ----------------
@app.post("/model/upload")
async def model_upload(request: Request, lab: str, arch: str, n: int, d: int, anchor_hash: str, class_hash: str, x_key: str = Header("")):
    auth(x_key)
    for k, v in (("anchor_hash", anchor_hash), ("class_hash", class_hash)):
        if kv(k) and kv(k) != v: raise HTTPException(409, f"{k} mismatch: {v} vs server {kv(k)}")
    p = f"{DATA}/models/{lab}__{arch}.pt"; open(p, "wb").write(await request.body())
    with lock: db.execute("INSERT OR REPLACE INTO models VALUES(?,?,?,?,?,?,?,?)", (lab, arch, n, d, anchor_hash, class_hash, p, time.time())); db.commit()
    return {"ok": True}

@app.post("/model/aggregate")
def model_aggregate(arch: str, x_key: str = Header("")):
    import torch
    from ..stage1.aggregation import fedavg, AggregationError
    auth(x_key)
    with lock: rows = db.execute("SELECT lab,n,d,anchor_hash,class_hash,path FROM models WHERE arch=?", (arch,)).fetchall()
    if not rows: raise HTTPException(404, f"no uploaded {arch} students")
    models = [dict(state=torch.load(r[5], map_location="cpu", weights_only=True)["state"], arch=arch, d=r[2], anchor_hash=r[3], class_hash=r[4], n=r[1]) for r in rows]
    try: state, rep = fedavg(models)
    except AggregationError as e: raise HTTPException(409, str(e))
    torch.save(dict(state=state, arch=arch, d=rep["d"], anchor_hash=rep["anchor_hash"], class_hash=rep["class_hash"], n=rep["n"]), f"{DATA}/models/global__{arch}.pt"); return rep

@app.get("/model/global")
def model_global(arch: str, x_key: str = Header("")):
    auth(x_key); p = f"{DATA}/models/global__{arch}.pt"
    if not os.path.exists(p): raise HTTPException(404, "not aggregated yet")
    return Response(open(p, "rb").read(), media_type="application/octet-stream")

# ---------------- Federated rounds: Mac hands out the global students, Jetsons send updates, one independent FedAvg per architecture ----------------
_fed = None
def fed():
    global _fed
    with lock:
        if _fed is None:
            from ..stage1.federation import RoundManager       # needs torch, which the packet-only server does not
            _fed = RoundManager(db, lock, DATA)
    return _fed

def _fl(fn, *a):
    from ..stage1.aggregation import AggregationError
    try: return fn(*a)
    except AggregationError as e: raise HTTPException(409, str(e))

@app.post("/fl/start")
def fl_start(b: FedStart, x_key: str = Header("")): auth(x_key); return _fl(lambda: fed().start(**b.model_dump()))

@app.post("/fl/init")
async def fl_init(request: Request, run: str, arch: str, x_key: str = Header("")):
    auth(x_key); blob = await request.body(); pins = {k: kv(k) for k in ("anchor_hash", "class_hash")}
    return await run_in_threadpool(_fl, lambda: fed().init_global(run, arch, blob, pins))

@app.post("/fl/update")
async def fl_update(request: Request, run: str, arch: str, round: int, lab: str, x_key: str = Header("")):
    auth(x_key); blob = await request.body()
    return await run_in_threadpool(_fl, lambda: fed().receive(run, arch, round, lab, blob))

@app.get("/fl/status")
def fl_status(x_key: str = Header("")): auth(x_key); return _fl(lambda: fed().status())

@app.get("/fl/global")
def fl_global(run: str, arch: str, round: int, x_key: str = Header("")):
    auth(x_key); return Response(_fl(lambda: fed().global_blob(run, arch, round)), media_type="application/octet-stream")
