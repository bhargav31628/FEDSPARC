"""Split ONE labelled image folder (root/<class>/*.jpg) into lab1, lab2, farm1, farm2 with partial class overlap, so the rig has a realistic non-IID setup.
  python scripts/split_dataset.py --src /path/PlantVillage --out datasets --lab-cover 0.7 --farm-cover 0.4 --seed 0 [--link]
Labs get disjoint image sets; farms get a held-out image set of their own class subset (labels kept in <farm>_labeled/ for scoring only)."""
import argparse, os, random, shutil
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", default="datasets"); ap.add_argument("--lab-cover", type=float, default=0.7)
ap.add_argument("--farm-cover", type=float, default=0.4); ap.add_argument("--per-class", type=int, default=200); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--link", action="store_true"); a = ap.parse_args()
rng = random.Random(a.seed); classes = sorted(d for d in os.listdir(a.src) if os.path.isdir(os.path.join(a.src, d)))
cover = set(); sets = {}
for name, frac in (("lab1", a.lab_cover), ("lab2", a.lab_cover), ("farm1", a.farm_cover), ("farm2", a.farm_cover)): sets[name] = set(rng.sample(classes, max(2, int(frac * len(classes))))); cover |= sets[name] if name.startswith("lab") else set()
for c in set(classes) - cover:                                   # every farm class must be held by at least one lab
    if any(c in sets[f] for f in ("farm1", "farm2")): sets[rng.choice(["lab1", "lab2"])].add(c)
def put(files, dst, lbl):
    os.makedirs(dst, exist_ok=True)
    for f in files: (os.symlink if a.link else shutil.copy)(os.path.abspath(f), os.path.join(dst, os.path.basename(f))) if not os.path.exists(os.path.join(dst, os.path.basename(f))) else None
for c in classes:
    files = sorted(os.path.join(a.src, c, f) for f in os.listdir(os.path.join(a.src, c))); rng.shuffle(files); files = files[: a.per_class * 4]; q = len(files) // 4
    parts = dict(lab1=files[:q], lab2=files[q:2 * q], farm1=files[2 * q:3 * q], farm2=files[3 * q:])
    for name, fs in parts.items():
        if c in sets[name]:
            if name.startswith("lab"): put(fs, f"{a.out}/{name}/{c}", c)
            else: put(fs, f"{a.out}/{name}/images", c); put(fs, f"{a.out}/{name}_labeled/{c}", c)
for k, v in sets.items(): print(k, len(v), "classes")
