"""First experiment: 10 classes per lab (8 shared), 8 classes per farm, every farm class held by at least one lab.
  python scripts/build_demo_data.py --pv raw/PlantVillage --pd raw/PlantDoc --out demo
Needs the two dataset clones described in scripts/build_rig_data.py.
farmN = PlantVillage photos of leaves no lab has (same photo style as the labs). farmN_field = PlantDoc field photos (real domain shift)."""
import argparse, collections, hashlib, json, os, random, shutil, sys
from PIL import Image, ImageOps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rig_data import EXT, FARM1, FARM2, PV_RENAME, leaf_key

SHARED = ["Apple___Apple_scab", "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Grape___Black_rot",
          "Potato___Early_blight", "Soybean___healthy", "Squash___Powdery_mildew", "Tomato___Septoria_leaf_spot"]
LABS = {"lab1": SHARED + ["Blueberry___healthy", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"], "lab2": SHARED + ["Peach___healthy", "Raspberry___healthy"]}
# Photos per class on each farm: uneven on purpose, so there are real class priors to estimate.
FARMS = {
    "farm1": {"Apple___Apple_scab": 60, "Potato___Early_blight": 50, "Blueberry___healthy": 45, "Grape___Black_rot": 40, "Soybean___healthy": 35, "Raspberry___healthy": 30, "Corn_(maize)___Common_rust_": 25, "Squash___Powdery_mildew": 15},
    "farm2": {"Tomato___Septoria_leaf_spot": 60, "Corn_(maize)___Northern_Leaf_Blight": 50, "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 45, "Squash___Powdery_mildew": 40, "Corn_(maize)___Common_rust_": 35, "Peach___healthy": 30, "Potato___Early_blight": 25, "Apple___Apple_scab": 15},
}

def take(ids, leaves, n):
    """Pop whole leaves until n photos are collected (a leaf never crosses splits)."""
    out = []
    while ids and len(out) < n: out += leaves[ids.pop()]
    return out[:n]

def write_farm(out, farm, items, rng, size):
    rng.shuffle(items); os.makedirs(f"{out}/{farm}/images")
    for i, (c, p) in enumerate(items):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); s = size / min(im.size)
        if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        f = f"{farm}_{i:04d}.jpg"; im.save(f"{out}/{farm}/images/{f}", quality=95)      # neutral names: labels must not leak
        os.makedirs(f"{out}/{farm}_labeled/{c}", exist_ok=True); shutil.copyfile(f"{out}/{farm}/images/{f}", f"{out}/{farm}_labeled/{c}/{f}")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pv", required=True); ap.add_argument("--pd", required=True); ap.add_argument("--out", default="demo")
    ap.add_argument("--train", type=int, default=200); ap.add_argument("--val", type=int, default=30); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    if os.path.exists(a.out): raise SystemExit(f"{a.out} already exists; pick another --out")
    rng = random.Random(a.seed); color = f"{a.pv}/raw/color"; lm = json.load(open(f"{a.pv}/leaf-map.json")); inv = {v: k for k, v in PV_RENAME.items()}
    farm_items = {f: [] for f in FARMS}
    for c in sorted(set(LABS["lab1"]) | set(LABS["lab2"])):
        d = f"{color}/{inv.get(c, c)}"; leaves = collections.defaultdict(list)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(EXT): leaves[leaf_key(inv.get(c, c), f, lm)].append(f)
        ids = sorted(leaves); rng.shuffle(ids)
        for farm, want in FARMS.items(): farm_items[farm] += [(c, f"{d}/{f}") for f in take(ids, leaves, want.get(c, 0))]
        for lab, cls in LABS.items():
            if c in cls:
                for part, n in ((lab + "_val", a.val), (lab, a.train)):
                    fs = take(ids, leaves, n); assert len(fs) == n, (lab, c, len(fs)); os.makedirs(f"{a.out}/{part}/{c}")
                    for f in fs: shutil.copyfile(f"{d}/{f}", f"{a.out}/{part}/{c}/{f}")
    for farm, items in farm_items.items(): write_farm(a.out, farm, items, rng, 256)
    found = collections.defaultdict(list)
    for folder, c in {**FARM1, **FARM2}.items():
        for part in ("train", "test"):
            d = f"{a.pd}/{part}/{folder}"
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.lower().endswith(EXT): found[hashlib.md5(open(f"{d}/{f}", "rb").read()).hexdigest()].append((c, f"{d}/{f}"))
    by = collections.defaultdict(list)
    for h in found.values():
        if len({c for c, _ in h}) == 1: by[h[0][0]].append(h[0][1])
    field = {f: [] for f in FARMS}
    for c in sorted(by):
        have = [f for f in FARMS if c in FARMS[f]]; rng.shuffle(by[c])
        for i, f in enumerate(have): field[f] += [(c, p) for p in by[c][i::len(have)][: FARMS[f][c]]]
    for farm, items in field.items(): write_farm(a.out, farm + "_field", items, rng, 320)
    rep = {s: {c: len(os.listdir(f"{a.out}/{s}/{c}")) for c in sorted(os.listdir(f"{a.out}/{s}"))} for s in sorted(os.listdir(a.out)) if not s.endswith(("farm1", "farm2", "_field"))}
    json.dump(rep, open(f"{a.out}/split_summary.json", "w"), indent=1)
    for s, v in rep.items(): print(f"{s:22s} {len(v):2d} classes {sum(v.values()):5d} images")

if __name__ == "__main__": main()
