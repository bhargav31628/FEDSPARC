"""Two labs with two DIFFERENT African field datasets; both farms get a MIXTURE of photos no lab trained on.
  python scripts/build_field_data.py                     # downloads everything, cleans, splits, makes one zip per device
  python scripts/build_field_data.py --zenodo-only       # backup if data.mendeley.com does not work: lab1 = maize, lab2 = beans, both from Zenodo
Tanzania  maize + common beans, Zenodo 15685236 and 15685315 (CC BY 4.0): one zip per class, 67,770 photos, 8.6 GB.
Ghana     cashew, cassava, maize, tomato: Mendeley bwh3zbpkpv (CC BY 4.0). Only the 24,881 RAW photos are used. The 102,976 "augmented" ones are edited copies of them.
          The site offers one 7.86 GB bundle; this script fetches only the raw part of it when the server allows that, else the whole bundle.
          Already downloaded it in a browser? It is found in Downloads, or give it with --ghana.

  lab1   (ResNet-18)  Tanzania, 20,000 photos, 6 classes
  lab2   (ResNet-50)  Ghana, everything that is left after cleaning and the farms, 22 classes
  farm1, farm2        2,250 photos each, half Tanzania and half Ghana, only some of the classes
Cleaning removes unreadable, tiny, dark, washed-out, flat, blurred and plant-free photos, exact and near-identical copies, and copies that carry two different labels.
Farm photos come from the end of each class's file order (neighbouring files are often shots of the same plant), and any that still look like a training photo are dropped.
Look at OUT/review/*.jpg afterwards: it shows what was removed and what was kept."""
import argparse, collections, concurrent.futures as cf, hashlib, io, json, os, random, re, shutil, sys, time, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
Z = "https://zenodo.org/records/{}/files/{}?download=1"; MZ, BN = 15685236, 15685315
GHANA_URL = "https://data.mendeley.com/public-api/zip/bwh3zbpkpv/download/1"      # the page's own "Download All" link
# class, record, file, md5 (from the Zenodo pages)
TANZANIA = [("Maize___healthy", MZ, "healthy1.zip", "0f8d02d545e1faeae637f2f7a8615964"), ("Maize___lethal_necrosis", MZ, "mln1.zip", "5cac59170bb20b3b9833841358598b53"), ("Maize___streak_virus", MZ, "msv1.zip", "7f3483cbb3a1e658f8df74fe050b1bcc"),
            ("Bean___healthy", BN, "healthy1.zip", "7cf7789c3b8c84ccf89e45234506f91f"), ("Bean___rust", BN, "rust1.zip", "3147aecedfcb5a4ff85b899c9882c817"), ("Bean___anthracnose", BN, "anthra.zip", "b42f3a3fc39acafdc7892eaea9879f2f")]
MORE = [("Maize___healthy", MZ, "healthy2.zip", "c8d2c69501f9703e7cd503e99782f3ff"), ("Maize___lethal_necrosis", MZ, "mln2.zip", "6c71a995a038d2910a958c615e3710b9"), ("Maize___streak_virus", MZ, "msv2.zip", "c9e5979aeda022d9dc13dd8597f34671"),
        ("Bean___healthy", BN, "healthy2.zip", "2f59d0157f3864ff5086f53805c7a8e3"), ("Bean___rust", BN, "rust2.zip", "5f1c26cd9ba615430781fd68005336f0")]
# crop folder, words in the class folder name -> class. Checked in order.
GHANA = {"cashew": [("anthrac", "anthracnose"), ("gum", "gummosis"), ("miner", "leaf_miner"), ("rust", "red_rust"), ("healthy", "healthy")],
         "cassava": [("bacterial", "bacterial_blight"), ("brown", "brown_spot"), ("mite", "green_mite"), ("mosaic", "mosaic"), ("healthy", "healthy")],
         "maize": [("army", "fall_armyworm"), ("grass", "grasshopper"), ("beetle", "leaf_beetle"), ("blight", "leaf_blight"), ("spot", "leaf_spot"), ("streak", "streak_virus"), ("healthy", "healthy")],
         "tomato": [("septoria", "septoria_leaf_spot"), ("vertic", "verticillium_wilt"), ("curl", "leaf_curl"), ("blight", "leaf_blight"), ("healthy", "healthy")]}
LAB1_MIX = {"Maize___healthy": 4500, "Bean___healthy": 4000, "Maize___lethal_necrosis": 3800, "Maize___streak_virus": 3200, "Bean___rust": 2700, "Bean___anthracnose": 1800}      # uneven on purpose
FARMS = {"farm1": {"T": {"Maize___healthy": 325, "Maize___lethal_necrosis": 300, "Bean___rust": 200, "Maize___streak_virus": 175, "Bean___healthy": 125},
                   "G": {"Cassava___bacterial_blight": 350, "Cassava___brown_spot": 220, "Cassava___mosaic": 170, "Maize___leaf_blight": 150, "Cassava___healthy": 130, "Maize___streak_virus": 105}},
         "farm2": {"T": {"Bean___healthy": 325, "Bean___anthracnose": 300, "Maize___healthy": 200, "Bean___rust": 150, "Maize___lethal_necrosis": 150},
                   "G": {"Tomato___septoria_leaf_spot": 330, "Cashew___anthracnose": 230, "Tomato___leaf_blight": 200, "Cashew___red_rust": 190, "Cashew___leaf_miner": 110, "Tomato___leaf_curl": 65}}}
NAMES = sorted({c for c, *_ in TANZANIA} | {f"{k.capitalize()}___{v}" for k, vs in GHANA.items() for _, v in vs})
# --zenodo-only: no class is shared by the two labs
MAIZE_MIX = {"Maize___healthy": 8000, "Maize___lethal_necrosis": 6500, "Maize___streak_virus": 5500}; BEAN_MIX = {"Bean___healthy": 8000, "Bean___rust": 6000, "Bean___anthracnose": 6000}
ZFARMS = {"farm1": {"T": {"Maize___lethal_necrosis": 725, "Maize___healthy": 400}, "G": {"Bean___healthy": 700, "Bean___rust": 425}}, "farm2": {"T": {"Maize___streak_virus": 625, "Maize___healthy": 500}, "G": {"Bean___anthracnose": 650, "Bean___healthy": 475}}}
natural = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

# ---- getting the photos ----
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

def download(url, path, want, tries=30):
    """Resumes after a dropped connection; the finished file must match the published checksum."""
    import requests
    ok = path + ".ok"
    if os.path.exists(path) and (os.path.exists(ok) or (want and md5(path) == want)): open(ok, "w").close(); print(f"  have {os.path.basename(path)}"); return
    part = path + ".part"; os.makedirs(os.path.dirname(path), exist_ok=True)
    for i in range(tries):
        at = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={at}-"} if at else {}, stream=True, timeout=60) as r:
                if r.status_code == 416: pass                                   # nothing left to send
                else:
                    r.raise_for_status()
                    if at and r.status_code != 206: at = 0                       # the server ignored the resume request
                    total = at + int(r.headers.get("content-length", 0)); t = 0
                    with open(part, "ab" if at else "wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b); at += len(b)
                            if time.time() - t > 1: t = time.time(); print(f"\r  {os.path.basename(path)} {at/1e9:.2f} of {total/1e9:.2f} GB   ", end="", flush=True)
                    if total and at < total: raise OSError("connection closed early")
            if (md5(part) != want) if want else not zipfile.is_zipfile(part): os.remove(part); print("\n  checksum differs, downloading again", flush=True); continue
            os.replace(part, path); open(ok, "w").close(); print(f"\r  {os.path.basename(path)} done and verified          ", flush=True); return
        except (requests.RequestException, OSError) as e: wait = min(60, 5 * (i + 1)); print(f"\n  {type(e).__name__}, continuing in {wait} s", flush=True); time.sleep(wait)
    raise SystemExit(f"Could not download {url}. Run the same command again: it continues where it stopped.")

class Web(io.RawIOBase):
    """A file on a web server that can be read in pieces."""
    def __init__(self, url):
        import requests
        self.s = requests.Session(); self.url, self.at = url, 0
        with self.s.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r: r.raise_for_status(); self.size = int(r.headers["content-range"].split("/")[1]) if r.status_code == 206 else 0
    def piece(self, a, b, tries=12):
        """Bytes a..b-1."""
        import requests
        for i in range(tries):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b-1}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a: return r.content
            except requests.RequestException: pass
            time.sleep(min(60, 3 * (i + 1)))
        raise SystemExit("\nThe Ghana download stopped answering. Run the same command again: it continues where it stopped.")
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at
    def seek(self, n, whence=0): self.at = n + (0, self.at, self.size)[whence]; return self.at
    def readinto(self, b):
        n = min(len(b), self.size - self.at)
        if n <= 0: return 0
        b[:n] = self.piece(self.at, self.at + n); self.at += n; return n

raw_only = lambda n: "augment" not in n.lower() and re.search(r"raw[ _+-]*data", n.lower())
def fetch_ghana(folder):
    """The raw photos out of the official bundle, without the 6.6 GB of augmented copies. Pieces are written at their own place in a zip of the full (mostly empty) size, so an interrupted run continues."""
    import requests
    out = os.path.join(folder, "ghana.zip"); done = out + ".ok"; part = out + ".part"; note = out + ".pieces"; os.makedirs(folder, exist_ok=True)
    if os.path.exists(done): print("  have ghana.zip"); return out
    try: w = Web(GHANA_URL)
    except requests.RequestException as e: raise SystemExit(f"data.mendeley.com did not answer ({e}).\nTry again later, or click 'Download All' on https://data.mendeley.com/datasets/bwh3zbpkpv/1 and run this again, or use --zenodo-only.")
    if not w.size: print("  this server only sends the whole 7.86 GB bundle", flush=True); download(GHANA_URL, out, None); return out
    z = zipfile.ZipFile(io.BufferedReader(w, 1 << 21)); every = sorted(z.infolist(), key=lambda e: e.header_offset); ends = [e.header_offset for e in every[1:]] + [z.start_dir]; spans = []
    for e, end in zip(every, ends):
        if raw_only(e.filename):
            if spans and spans[-1][1] == e.header_offset: spans[-1][1] = end
            else: spans.append([e.header_offset, end])
    if not spans: raise SystemExit("The Ghana bundle has no 'Raw Data' folder any more. Use --zenodo-only.")
    step = 1 << 23; todo = [(a, min(a + step, e)) for s, e in spans + [[z.start_dir, w.size]] for a in range(s, e, step)]; total = sum(b - a for a, b in todo); tag = str(w.size)
    have = set(open(note).read().split()) if os.path.exists(note) and os.path.exists(part) else set()
    if have and tag not in have: have = set()                                     # the bundle changed since the last try
    if not have:
        with open(part, "wb") as f: f.truncate(w.size)
        open(note, "w").write(tag + "\n")
    got = sum(b - a for a, b in todo if f"{a}-{b}" in have); left = [t for t in todo if f"{t[0]}-{t[1]}" not in have]
    with cf.ThreadPoolExecutor(4) as ex, open(part, "r+b") as f, open(note, "a") as n:
        for k in range(0, len(left), 8):                                         # a few pieces at a time keeps memory small
            for (a, b), data in zip(left[k:k + 8], ex.map(lambda t: w.piece(*t), left[k:k + 8])): f.seek(a); f.write(data); f.flush(); n.write(f"{a}-{b}\n"); n.flush(); got += b - a; print(f"\r  ghana.zip (raw photos only) {got/1e9:.2f} of {total/1e9:.2f} GB   ", end="", flush=True)
    os.replace(part, out); open(done, "w").close(); os.remove(note); print("\r  ghana.zip done                                   ", flush=True); return out

def find_ghana(given, folder):
    """A copy the user already has, else the download."""
    if given:
        p = os.path.expanduser(given)
        if not os.path.exists(p): raise SystemExit(f"{p} does not exist.")
        return p
    d = os.path.expanduser("~/Downloads")
    try: names = sorted(os.listdir(d))
    except OSError: names = []                                                    # macOS may not let Terminal look into Downloads
    for f in names:
        q = os.path.join(d, f)
        if re.search(r"raw[ _+-]*data|crop[ _+-]*pest|bwh3zbpkpv", f.lower()) and (os.path.isdir(q) or zipfile.is_zipfile(q)) and any(map(ghana_class, listing(q))): return q
    return fetch_ghana(folder)

def ghana_class(path):
    parts = [p.lower() for p in path.replace("\\", "/").split("/")[:-1]]
    for i in range(len(parts) - 1, -1, -1):
        crop = next((k for q in reversed(parts[:i + 1]) for k in GHANA if k in q), None)
        for word, c in GHANA.get(crop, []):
            if word in parts[i]: return f"{crop.capitalize()}___{c}"

def listing(src):
    """Photo names in a zip or folder. If it holds raw and augmented photos, only the raw ones."""
    if os.path.isdir(src): v = [os.path.relpath(os.path.join(d, f), src) for d, _, fs in os.walk(src) for f in fs]
    else:
        with zipfile.ZipFile(src) as z: v = z.namelist()
    v = [n for n in v if n.lower().endswith(EXT) and "__MACOSX" not in n and not os.path.basename(n).startswith(".")]
    return [n for n in v if raw_only(n)] if any("augment" in n.lower() for n in v) else v

# ---- looking at one photo ----
_open = {}
def look(job):
    """Read one photo, judge it, save a small copy. -> (reason or None, fingerprints)"""
    src, name, out, size = job
    try:
        if os.path.isdir(src): raw = open(os.path.join(src, name), "rb").read()
        else:
            if src not in _open: _open[src] = zipfile.ZipFile(src)
            raw = _open[src].read(name)
        im = Image.open(io.BytesIO(raw)); short = min(im.size); im.draft("RGB", (size * 2, size * 2)); im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception: return "unreadable", None
    if min(im.size) > size: s = size / min(im.size); im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(out, quality=92); g = np.asarray(im.convert("L"), np.float32); hsv = np.asarray(im.resize((64, 64)).convert("HSV"), np.int16)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    plant = ((hsv[..., 0] > 10) & (hsv[..., 0] < 130) & (hsv[..., 1] > 40) & (hsv[..., 2] > 30)).mean()          # brown, yellow, green
    why = "tiny" if short < 128 else "dark" if g.mean() < 25 else "washed_out" if g.mean() > 238 and plant < 0.08 else "flat" if g.std() < 10 else "blurred" if lap.var() < 12 else "no_plant" if plant < 0.03 else None
    d = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), np.int16); bits = np.packbits((d[:, 1:] > d[:, :-1]).ravel())
    return why, (hashlib.md5(raw).hexdigest(), int.from_bytes(bits.tobytes(), "big"), np.asarray(im.resize((6, 6), Image.BOX), np.uint8).ravel().tobytes())

POP = np.array([bin(i).count("1") for i in range(65536)], np.uint8)
def bits_apart(a, b): x = a ^ b; return POP[x & 65535] + POP[(x >> np.uint64(16)) & np.uint64(65535)] + POP[(x >> np.uint64(32)) & np.uint64(65535)] + POP[x >> np.uint64(48)]

def near_pairs(H, T, max_bits=3, max_diff=8):
    """Pairs (i < j) with almost the same picture: 64-bit hashes at most 3 bits apart (then one of the four 16-bit pieces is equal) and similar colours."""
    for s in (0, 16, 32, 48):
        key = (H >> np.uint64(s)) & np.uint64(65535); order = np.argsort(key, kind="stable"); cut = np.flatnonzero(np.diff(key[order])) + 1
        for grp in np.split(order, cut):
            for k in range(len(grp) - 1):
                r = grp[k + 1:]; r = r[bits_apart(H[r], H[grp[k]]) <= max_bits]
                if len(r): r = r[np.abs(T[r] - T[grp[k]]).mean(1) <= max_diff]
                for j in r: yield int(grp[k]), int(j)

def sheet(paths, out, title, n=60, cols=10, w=150):
    paths = random.Random(0).sample(paths, min(n, len(paths))); im = Image.new("RGB", (cols * w, 24 + w * -(-len(paths) // cols)), "white"); ImageDraw.Draw(im).text((6, 6), title, fill="black")
    for i, p in enumerate(paths): im.paste(ImageOps.fit(Image.open(p), (w - 4, w - 4)), (i % cols * w + 2, 24 + i // cols * w + 2))
    im.save(out, quality=88)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ghana", help="a copy you already have: zip or unpacked folder"); ap.add_argument("--zenodo-only", action="store_true", help="backup without Ghana: lab1 = Tanzania maize, lab2 = Tanzania beans"); ap.add_argument("--raw", default=os.path.join(HERE, "raw", "tanzania"), help="where the downloads are kept"); ap.add_argument("--out", default=os.path.join(HERE, "datasets", "field"))
    ap.add_argument("--lab1", type=int, default=20000); ap.add_argument("--more", action="store_true", help="also fetch a second Tanzania zip per class (6.9 GB more), if cleaning leaves too few"); ap.add_argument("--size", type=int, default=256, help="short side of the saved photos")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--scale", type=float, default=1.0, help="shrink every target, for a quick trial"); a = ap.parse_args(); a.out = os.path.abspath(os.path.expanduser(a.out)); a.raw = os.path.expanduser(a.raw)
    if os.path.exists(a.out): raise SystemExit(f"{a.out} already exists. Delete or rename it first.")
    files = TANZANIA + (MORE if a.more else []); jobs = []; zo = a.zenodo_only; src = {"T": "Maize", "G": "Beans"} if zo else {"T": "Tanzania", "G": "Ghana"}; FM = ZFARMS if zo else FARMS; MIX = {"T": MAIZE_MIX, "G": BEAN_MIX} if zo else {"T": LAB1_MIX}
    if not zo:
        ghana = find_ghana(a.ghana, a.raw); names = listing(ghana); per = collections.Counter(filter(None, map(ghana_class, names))); missing = [f"{k.capitalize()}___{v}" for k, vs in GHANA.items() for _, v in vs if not per[f"{k.capitalize()}___{v}"]]
        if missing: raise SystemExit(f"{ghana}: no photos found for {missing}. It is not the complete dataset; delete it and run this again.")
        if sum(per.values()) > 40000: raise SystemExit(f"{ghana} has {sum(per.values())} photos: that is the AUGMENTED set. Use the raw photos (24,881).")
        print(f"Ghana: {sum(per.values())} raw photos in {ghana}")
    print(f"Tanzania: {len(files)} zips", flush=True)
    for c, rec, f, h in files:
        p = os.path.join(a.raw, f"{rec}_{f}"); download(Z.format(rec, f), p, h); jobs += [("G" if zo and rec == BN else "T", c, p, n) for n in sorted(listing(p), key=natural)]
    if not zo: jobs += [("G", ghana_class(n), ghana, n) for n in sorted(names, key=natural) if ghana_class(n)]

    # ---- clean ----
    tmp = a.out + "_tmp"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); path = lambda i: f"{tmp}/{i:06d}.jpg"; print(f"looking at {len(jobs)} photos with {a.workers} workers", flush=True); t = time.time(); res = []
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(look, [(s, n, path(i), a.size) for i, (_, _, s, n) in enumerate(jobs)], chunksize=64)):
            res.append(r)
            if i % 2000 == 1999: print(f"\r  {i+1} of {len(jobs)}, {(time.time()-t)/(i+1)*(len(jobs)-i-1)/60:.0f} min left   ", end="", flush=True)
    print(); why = [r[0] for r in res]; ok = [i for i, w in enumerate(why) if w is None]; first, label = {}, lambda i: jobs[i][1]; twice = set()
    for i in ok:
        h = res[i][1][0]
        if h in first:
            why[i] = "exact_copy"
            if label(i) != label(first[h]): why[i] = why[first[h]] = "two_labels"; twice.add(h)
        else: first[h] = i
    ok = [i for i in ok if why[i] is None]; H = np.array([res[i][1][1] for i in ok], np.uint64); T = np.stack([np.frombuffer(res[i][1][2], np.uint8) for i in ok]).astype(np.int16)
    for x, y in sorted(set(near_pairs(H, T))):                                   # keep the first photo of every near-identical set
        i, j = ok[x], ok[y]
        if label(i) != label(j): why[i] = why[j] = "two_labels"
        elif why[i] is None and why[j] is None: why[j] = "near_copy"
    HH = np.zeros(len(jobs), np.uint64); TT = np.zeros((len(jobs), T.shape[1]), np.int16); HH[ok], TT[ok] = H, T
    good = collections.defaultdict(list)
    for i, w in enumerate(why):
        if w is None: good[jobs[i][0], label(i)].append(i)
    removed = {s: dict(collections.Counter(w for w, j in zip(why, jobs) if w and j[0] == s)) for s in "TG"}

    # ---- split: farms from the end of the file order, then validation, then training ----
    rng = random.Random(a.seed); farm = collections.defaultdict(list); spare = {}; val = {"T": [], "G": []}; pool = {}
    for (s, c), idx in good.items():
        want = {f: round(m[s].get(c, 0) * a.scale) for f, m in FM.items()}; n = min(sum(want.values()), int(0.15 * len(idx))); block = min(int(1.4 * n) + (10 if n else 0), int(0.2 * len(idx))); gap = max(5, len(idx) // 100)
        spare[s, c] = (want, n, idx[len(idx) - block:]); rest = idx[: max(0, len(idx) - block - gap)]; nv = min(200, max(5, round(0.04 * len(rest)))); val[s] += [(c, i) for i in rest[len(rest) - nv:]]; pool[s, c] = rest[: max(0, len(rest) - nv - gap)]
    train = {"G": [(c, i) for (s, c), v in pool.items() if s == "G" for i in v]}; left = round(a.lab1 * a.scale)
    for s, mix in MIX.items():
        have = lambda c: len(pool.get((s, c), [])); need = {c: round(v * left / sum(mix.values())) for c, v in mix.items()}; need[max(need, key=need.get)] += left - sum(need.values()); got = {c: min(need[c], have(c)) for c in need}
        while sum(got.values()) < left and any(have(c) > got[c] for c in got): c = max(got, key=lambda c: have(c) - got[c]); got[c] += 1      # one class ran short: take from the others
        train[s] = [(c, i) for c in got for i in rng.sample(pool.get((s, c), []), got[c])]
    tr = np.array([i for v in train.values() for _, i in v]); close = 0
    for (s, c), (want, n, block) in spare.items():
        clean = []
        for i in block:                                                          # a farm photo must not look like any training photo
            m = bits_apart(HH[tr], HH[i]) <= 6
            if m.any() and (np.abs(TT[tr[m]] - TT[i]).mean(1) <= 12).any(): close += 1
            else: clean.append(i)
        rng.shuffle(clean); tot = sum(want.values()); share = min(1.0, min(n, len(clean)) / tot) if tot else 0
        for f in want: k = int(want[f] * share); farm[f] += [(s, c, clean.pop()) for _ in range(min(k, len(clean)))]

    # ---- write ----
    part = {"T": "lab1", "G": "lab2"}; put = lambda i, p: (os.makedirs(os.path.dirname(p), exist_ok=True), shutil.copyfile(path(i), p))
    for s, l in part.items():
        for c, i in train[s]: put(i, f"{a.out}/{l}/{c}/{s}{i:06d}.jpg")
        for c, i in val[s]: put(i, f"{a.out}/{l}_val/{c}/{s}{i:06d}.jpg")
    origin = {}
    for f, its in sorted(farm.items()):
        rng.shuffle(its)
        for k, (s, c, i) in enumerate(its): n = f"{f}_{k:04d}.jpg"; put(i, f"{a.out}/{f}/images/{n}"); put(i, f"{a.out}/{f}_labeled/{c}/{n}"); origin[n] = src[s]
    os.makedirs(f"{a.out}/review")
    for w in sorted({w for w in why if w and w != "unreadable"}): v = [i for i, x in enumerate(why) if x == w]; sheet([path(i) for i in v], f"{a.out}/review/removed_{w}.jpg", f"REMOVED as {w}: {len(v)} photos")
    for s in part:
        for c in sorted({c for c, _ in train[s]}): v = [i for x, i in train[s] if x == c]; sheet([path(i) for i in v], f"{a.out}/review/kept_{part[s]}_{c}.jpg", f"KEPT {part[s]} {c}: {len(v)} photos", 30)
    shutil.rmtree(tmp); rep = dict(looked_at={src[k]: sum(j[0] == k for j in jobs) for k in "TG"}, removed={src[k]: removed[k] for k in "TG"}, farm_photos_dropped_for_looking_like_training=close, splits={}, farm_photo_origin=origin)
    for d in ("lab1", "lab1_val", "lab2", "lab2_val", "farm1_labeled", "farm2_labeled"): pc = {c: len(os.listdir(f"{a.out}/{d}/{c}")) for c in sorted(os.listdir(f"{a.out}/{d}"))}; rep["splits"][d] = dict(classes=len(pc), images=sum(pc.values()), per_class=pc)
    json.dump(rep, open(f"{a.out}/split_summary.json", "w"), indent=1); S = rep["splits"]
    for k, v in rep["removed"].items(): print(f"{k}: looked at {rep['looked_at'][k]}, removed {sum(v.values())} ({', '.join(f'{w} {n}' for w, n in sorted(v.items(), key=lambda t: -t[1]))})")
    print(f"\n{'class':32s}" + "".join(f"{h:>18s}" for h in ("lab1 ResNet-18", "lab2 ResNet-50", "farm1", "farm2")))
    def cell(d, c): n = S[d]["per_class"].get(c, 0); return "%d (%.1f%%)" % (n, 100 * n / S[d]["images"]) if n else "-"
    for c in [c for c in NAMES if any(c in S[d]["per_class"] for d in S)]: print(f"{c:32s}" + "".join(f"{cell(d, c):>18s}" for d in ("lab1", "lab2", "farm1_labeled", "farm2_labeled")))
    print(f"{'TOTAL':32s}" + "".join(f"{S[d]['images']:>18d}" for d in ("lab1", "lab2", "farm1_labeled", "farm2_labeled")))
    for f in FM: n = [origin[x] for x in origin if x.startswith(f)]; print(f"{f}: {n.count(src['T'])} {src['T']} + {n.count(src['G'])} {src['G']} photos")
    if S["lab1"]["images"] < left: print(f"\nNOTE: lab1 has fewer than {left} photos. Rename {a.out} and run again with --more.")

    # ---- one zip per device, unpacks to datasets/field/... inside the repo ----
    note = "Sources used in this folder: Tanzania maize (doi 10.5281/zenodo.15685236) and beans (doi 10.5281/zenodo.15685315), Mduma, Laizer, Kiriba 2025." + ("" if zo else "\nGhana, Dataset for Crop Pest and Disease Detection (doi 10.17632/bwh3zbpkpv.1), Mensah Kwabena et al. 2023.") + "\nThe farms have photos no lab trained on. All CC BY 4.0. Changes: subset, cleaned, resized, renamed (scripts/build_field_data.py).\n"; dst = os.path.dirname(a.out) + "/to_devices"; os.makedirs(dst, exist_ok=True)
    for z, ds in (("field_jetson1", ("lab1", "lab1_val")), ("field_jetson2", ("lab2", "lab2_val")), ("field_farms", ("farm1", "farm1_labeled", "farm2", "farm2_labeled"))):
        with zipfile.ZipFile(f"{dst}/{z}.zip", "w", zipfile.ZIP_STORED) as o:
            o.writestr(f"datasets/field/SOURCE_{z}.txt", note)
            for d in ds:
                for r, _, fs in os.walk(f"{a.out}/{d}"):
                    for f in sorted(fs): o.write(f"{r}/{f}", f"datasets/field/{os.path.relpath(f'{r}/{f}', a.out)}")
        print(f"{dst}/{z}.zip  {os.path.getsize(dst + '/' + z + '.zip')/1e6:.0f} MB")

if __name__ == "__main__": main()
