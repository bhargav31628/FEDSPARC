"""Build the data for the 2-Jetson / 2-Pi rig: PlantVillage on the labs, PlantDoc on the farms.

Get the two public datasets once (about 4 GB together with git history):
  git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset raw/PlantDoc
  git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset raw/PlantVillage
  git -C raw/PlantVillage sparse-checkout set raw/color raw/segmented

Then:
  python scripts/build_rig_data.py --pv raw/PlantVillage --pd raw/PlantDoc --out datasets
  python scripts/build_rig_data.py ... --lab2-look segmented     # lab2 gets background-removed photos, so the labs differ in look

Output (class names match configs/class_mapping.json):
  lab1/<class>/  lab2/<class>/            labelled training photos, one folder per Jetson
  lab1_val/<class>/  lab2_val/<class>/    labelled photos of leaves NOT used for training
  farm1/images/  farm2/images/            unlabelled field photos, one folder per Pi (neutral file names)
  farm1_labeled/<class>/  farm2_labeled/  the same field photos with labels, for SCORING only
  split_summary.json                      classes and image counts
"""
import argparse, collections, hashlib, json, os, random, shutil
from PIL import Image, ImageOps

# PlantVillage folder names that differ from configs/class_mapping.json. Left alone, LabeledFolder skips them.
PV_RENAME = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato___Spider_mites_Two-spotted_spider_mite",
}
# PlantDoc folder -> project class. "Tomato two spotted spider mites leaf" is left out: it has only 2 photos.
FARM1 = {  # vegetable farm
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
}
FARM2 = {  # fruit and field-crop farm
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}
EXT = (".jpg", ".jpeg", ".png")


def leaf_key(cls, fname, leaf_map):
    """Physical-leaf id (same rule as PlantVillage's own loader), so one leaf never lands in two splits."""
    s = os.path.splitext(fname.replace("_final_masked", "").split("___")[-1])[0].split("copy")[0].strip()
    hits = leaf_map.get(s.lower(), [])
    if len(hits) == 1:
        return hits[0]
    return next((h for h in hits if cls in h), "single_" + s)


def lab_classes(classes, rng):
    """About a third of the classes go to both labs, a third to lab1 only, a third to lab2 only, balanced per farm."""
    f1, f2 = set(FARM1.values()), set(FARM2.values())
    lab1, lab2, turn = set(), set(), 0
    for group in ([c for c in classes if c in f1], [c for c in classes if c in f2], [c for c in classes if c not in f1 | f2]):
        rng.shuffle(group)
        for c in group:
            if turn % 3 != 1: lab1.add(c)
            if turn % 3 != 2: lab2.add(c)
            turn += 1
    return lab1, lab2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pv", required=True, help="PlantVillage-Dataset clone")
    ap.add_argument("--pd", required=True, help="PlantDoc-Dataset clone")
    ap.add_argument("--out", default="datasets")
    ap.add_argument("--per-class", type=int, default=300, help="max training photos per class per lab")
    ap.add_argument("--val-per-class", type=int, default=50, help="max validation photos per class per lab")
    ap.add_argument("--lab2-look", choices=["color", "segmented"], default="color")
    ap.add_argument("--farm-size", type=int, default=320, help="short side of the farm photos in pixels")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    names = json.load(open(os.path.join(here, "configs", "class_mapping.json")))["classes"]
    targets = ["lab1", "lab2", "lab1_val", "lab2_val", "farm1", "farm2", "farm1_labeled", "farm2_labeled"]
    old = [t for t in targets if os.path.exists(os.path.join(a.out, t))]
    if old:
        raise SystemExit(f"{old} already exist in {a.out}. Move them or pick another --out, so old and new photos don't mix.")

    rng = random.Random(a.seed)
    counts = {t: collections.Counter() for t in targets if t not in ("farm1", "farm2")}

    # ---- labs: PlantVillage ----
    leaf_map = json.load(open(os.path.join(a.pv, "leaf-map.json")))
    color = os.path.join(a.pv, "raw", "color")
    src = {PV_RENAME.get(d, d): d for d in sorted(os.listdir(color)) if os.path.isdir(os.path.join(color, d))}
    if set(src) != set(names):
        raise SystemExit(f"PlantVillage folders and class_mapping.json differ: {sorted(set(src) ^ set(names))}")
    sets = dict(zip(("lab1", "lab2"), lab_classes(list(names), rng)))
    for c in names:
        leaves = collections.defaultdict(list)
        for f in sorted(os.listdir(os.path.join(color, src[c]))):
            if f.lower().endswith(EXT):
                leaves[leaf_key(src[c], f, leaf_map)].append(f)
        ids = sorted(leaves); rng.shuffle(ids)
        labs = [l for l in ("lab1", "lab2") if c in sets[l]]
        for i, lab in enumerate(labs):
            mine = ids[i::len(labs)]                       # labs never share a leaf
            total = sum(len(leaves[k]) for k in mine)
            want_val = min(a.val_per_class, max(1, round(0.15 * total)))
            val, train = [], []
            for k in mine:
                (val if len(val) < want_val else train).extend(leaves[k])
            look = a.lab2_look if lab == "lab2" else "color"
            for part, files in ((lab + "_val", val), (lab, train[: a.per_class])):
                dst = os.path.join(a.out, part, c); os.makedirs(dst, exist_ok=True)
                for f in files:
                    g = f if look == "color" else os.path.splitext(f)[0] + "_final_masked.jpg"
                    p = os.path.join(a.pv, "raw", look, src[c], g)
                    if not os.path.exists(p):              # a few photos have no segmented version
                        continue
                    shutil.copyfile(p, os.path.join(dst, g)); counts[part][c] += 1

    # ---- farms: PlantDoc ----
    found = collections.defaultdict(list)                  # content hash -> [(farm, class, path)]
    for farm, table in (("farm1", FARM1), ("farm2", FARM2)):
        for folder, c in table.items():
            for part in ("train", "test"):
                d = os.path.join(a.pd, part, folder)
                for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                    if f.lower().endswith(EXT):
                        p = os.path.join(d, f)
                        found[hashlib.md5(open(p, "rb").read()).hexdigest()].append((farm, c, p))
    photos, repeats, conflicts, unreadable = {"farm1": [], "farm2": []}, 0, 0, []
    for hits in found.values():
        if len({c for _, c, _ in hits}) > 1:               # same photo under two labels: label unknown, drop it
            conflicts += len(hits); continue
        repeats += len(hits) - 1
        photos[hits[0][0]].append(hits[0][1:])
    for farm, items in photos.items():
        items.sort(key=lambda t: t[1]); rng.shuffle(items)
        flat = os.path.join(a.out, farm, "images"); os.makedirs(flat, exist_ok=True)
        for i, (c, p) in enumerate(items):
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            except Exception as e:
                unreadable.append(f"{p}: {e}"); continue
            s = a.farm_size / min(im.size)
            if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            f = f"{farm}_{i:04d}.jpg"                      # neutral name: the label must not leak to the Pi
            im.save(os.path.join(flat, f), quality=92)
            dst = os.path.join(a.out, farm + "_labeled", c); os.makedirs(dst, exist_ok=True)
            shutil.copyfile(os.path.join(flat, f), os.path.join(dst, f)); counts[farm + "_labeled"][c] += 1

    rep = dict(seed=a.seed, lab2_look=a.lab2_look, per_class=a.per_class, shared_lab_classes=sorted(sets["lab1"] & sets["lab2"]),
               plantdoc_repeats_removed=repeats, plantdoc_conflicting_labels_removed=conflicts, plantdoc_unreadable=unreadable,
               splits={k: dict(classes=len(v), images=sum(v.values()), per_class=dict(sorted(v.items()))) for k, v in counts.items()})
    json.dump(rep, open(os.path.join(a.out, "split_summary.json"), "w"), indent=1)
    for k, v in rep["splits"].items(): print(f"{k:14s} {v['classes']:3d} classes {v['images']:6d} images")
    print("shared by both labs:", len(rep["shared_lab_classes"]), "| PlantDoc repeats removed:", repeats, "| conflicting labels removed:", conflicts, "| unreadable:", len(unreadable))


if __name__ == "__main__": main()
