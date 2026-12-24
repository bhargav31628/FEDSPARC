"""Two labs with two DIFFERENT datasets, two farms with photos nobody trained on.
  python scripts/build_two_source_data.py --pv raw/PlantVillage --pd raw/PlantDoc --out twolab
Needs the two dataset clones described in scripts/build_rig_data.py.

  lab1   PlantVillage (clean lab photos), all 38 classes, up to --lab1-cap photos each; small classes stay small on purpose
  lab2   PlantDoc (field photos), 27 classes
  farm1  PlantVillage photos of leaves lab1 does not have, 12 vegetable classes, uneven class mix
  farm2  PlantDoc photos lab2 does not have, 15 fruit and field-crop classes
Near-identical PlantDoc photos (the same web photo at another size or quality) always stay on the same side of the split."""
import argparse, collections, hashlib, json, os, random, shutil, sys
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rig_data import EXT, FARM1, FARM2, PV_RENAME, leaf_key

# photos per class on farm 1: uneven on purpose, so there is a real class mix to estimate
FARM1_MIX = {"Tomato___Septoria_leaf_spot": 80, "Potato___Early_blight": 70, "Tomato___Late_blight": 60, "Tomato___Bacterial_spot": 55, "Potato___Late_blight": 50, "Tomato___Leaf_Mold": 45,
             "Tomato___Early_blight": 40, "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 35, "Pepper,_bell___Bacterial_spot": 30, "Tomato___healthy": 25, "Pepper,_bell___healthy": 20, "Tomato___Tomato_mosaic_virus": 15}

def dhash(im, n=8):
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.LANCZOS), dtype=np.int16); return (g[:, 1:] > g[:, :-1]).ravel()

def groups(hashes, max_bits=4):
    """Union-find over photos whose 64-bit difference hashes differ in at most max_bits bits."""
    H = np.stack(hashes); p = list(range(len(H)))
    def f(i):
        while p[i] != i: p[i] = p[p[i]]; i = p[i]
        return i
    for i in range(len(H)):
        for j in np.where((H[i + 1:] != H[i]).sum(1) <= max_bits)[0]: p[f(i)] = f(i + 1 + int(j))
    return [f(i) for i in range(len(H))]

def shrink(im, size):
    s = size / min(im.size); return im if s >= 1 else im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pv", required=True); ap.add_argument("--pd", required=True); ap.add_argument("--out", default="twolab"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lab1-cap", type=int, default=400); ap.add_argument("--farm2-share", type=float, default=0.3); ap.add_argument("--size", type=int, default=320); a = ap.parse_args()
    if os.path.exists(a.out): raise SystemExit(f"{a.out} already exists; pick another --out")
    rng = random.Random(a.seed); save = lambda im, p: (os.makedirs(os.path.dirname(p), exist_ok=True), im.save(p, quality=95))

    # ---- PlantVillage -> farm1 first (whole leaves), then lab1 validation, then lab1 ----
    lm = json.load(open(f"{a.pv}/leaf-map.json")); inv = {v: k for k, v in PV_RENAME.items()}; names = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "class_mapping.json")))["classes"]; farm1 = []
    for c in names:
        d = f"{a.pv}/raw/color/{inv.get(c, c)}"; leaves = collections.defaultdict(list)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(EXT): leaves[leaf_key(inv.get(c, c), f, lm)].append(f)
        ids = sorted(leaves); rng.shuffle(ids); total = sum(map(len, leaves.values()))
        def take(n):
            out = []
            while ids and len(out) < n: out += leaves[ids.pop()]
            return out[:n]
        farm1 += [(c, f"{d}/{f}") for f in take(FARM1_MIX.get(c, 0))]
        for part, n in (("lab1_val", max(5, min(30, total // 10))), ("lab1", a.lab1_cap)):
            os.makedirs(f"{a.out}/{part}/{c}")
            for f in take(n): shutil.copyfile(f"{d}/{f}", f"{a.out}/{part}/{c}/{f}")

    # ---- PlantDoc: drop exact repeats and conflicting labels, group near-duplicates, split by group ----
    byhash = collections.defaultdict(list)
    for folder, c in {**FARM1, **FARM2}.items():
        for part in ("train", "test"):
            d = f"{a.pd}/{part}/{folder}"
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.lower().endswith(EXT): byhash[hashlib.md5(open(f"{d}/{f}", "rb").read()).hexdigest()].append((c, f"{d}/{f}"))
    items = [v[0] for v in byhash.values() if len({c for c, _ in v}) == 1]; ims = [shrink(ImageOps.exif_transpose(Image.open(p)).convert("RGB"), a.size) for _, p in items]
    gid = groups([dhash(im) for im in ims]); bygroup = collections.defaultdict(list)
    for i, g in enumerate(gid): bygroup[g].append(i)
    mixed = [g for g, v in bygroup.items() if len({items[i][0] for i in v}) > 1]; farm2c = set(FARM2.values()); farm2 = []; conflict = sum(len(bygroup[g]) for g in mixed)
    perclass = collections.defaultdict(list)
    for g, v in bygroup.items():
        if g not in mixed: perclass[items[v[0]][0]].append(v)
    for c in sorted(perclass):
        gs = perclass[c]; rng.shuffle(gs); n = sum(map(len, gs)); want = {"farm2": round(a.farm2_share * n) if c in farm2c else 0, "lab2_val": max(4, round(0.08 * n))}; got = collections.Counter()
        for v in gs:
            part = next((p for p in ("farm2", "lab2_val") if got[p] < want[p]), "lab2"); got[part] += len(v)
            for i in v:
                if part == "farm2": farm2.append((c, ims[i]))
                else: save(shrink(ims[i], a.size), f"{a.out}/{part}/{c}/pd_{i:04d}.jpg")

    for farm, its in (("farm1", [(c, Image.open(p).convert("RGB")) for c, p in farm1]), ("farm2", farm2)):
        rng.shuffle(its)
        for i, (c, im) in enumerate(its):
            f = f"{farm}_{i:04d}.jpg"; save(shrink(im, a.size), f"{a.out}/{farm}/images/{f}"); os.makedirs(f"{a.out}/{farm}_labeled/{c}", exist_ok=True); shutil.copyfile(f"{a.out}/{farm}/images/{f}", f"{a.out}/{farm}_labeled/{c}/{f}")
    rep = dict(near_duplicate_groups=sum(len(v) > 1 for v in bygroup.values()), near_duplicates_with_two_labels_removed=conflict, splits={})
    for s in ("lab1", "lab1_val", "lab2", "lab2_val", "farm1_labeled", "farm2_labeled"):
        pc = {c: len(os.listdir(f"{a.out}/{s}/{c}")) for c in sorted(os.listdir(f"{a.out}/{s}"))}; rep["splits"][s] = dict(classes=len(pc), images=sum(pc.values()), per_class=pc)
        print(f"{s:14s} {len(pc):3d} classes {sum(pc.values()):6d} images | smallest {min(pc.values())}, largest {max(pc.values())}")
    json.dump(rep, open(f"{a.out}/split_summary.json", "w"), indent=1); print("PlantDoc near-duplicate groups:", rep["near_duplicate_groups"], "| photos removed because near-copies have different labels:", conflict)

if __name__ == "__main__": main()
