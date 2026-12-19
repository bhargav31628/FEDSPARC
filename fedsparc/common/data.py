"""Datasets with a SHARED class list. Folder layout: root/<class_name>/*.jpg (ImageFolder style). Class ids come from class_mapping.json, never from folder order."""
import os, warnings
from PIL import Image
import torch
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG")

class LabeledFolder(torch.utils.data.Dataset):
    def __init__(self, root, class_names, transform=None, max_per_class=None):
        cid = {n: i for i, n in enumerate(class_names)}; self.items = []; self.transform = transform; self.root = root; skipped = []
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if not os.path.isdir(p): continue
            if name not in cid: skipped.append(name); continue
            files = sorted(f for f in os.listdir(p) if f.endswith(IMG_EXT))[:max_per_class]; self.items += [(os.path.join(p, f), cid[name]) for f in files]
        if skipped: warnings.warn(f"folders not in class_mapping.json were skipped: {skipped[:5]}...")
        if not self.items: raise RuntimeError(f"no images found under {root} for the classes in class_mapping.json")
        self.targets = [t for _, t in self.items]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]; img = Image.open(p).convert("RGB"); return (self.transform(img) if self.transform else img), y

class UnlabeledFolder(torch.utils.data.Dataset):
    """Any images under root (recursive). Returns (image, -1) so loaders have the same shape as labelled ones."""
    def __init__(self, root, transform=None, max_images=None):
        self.files = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith(IMG_EXT))[:max_images]; self.transform = transform
        if not self.files: raise RuntimeError(f"no images under {root}")
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB"); return (self.transform(img) if self.transform else img), -1

def loader(ds, bs=32, shuffle=False, workers=2): return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers)

def pick_device(prefer=None):
    if prefer and prefer != "auto": return prefer
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"

@torch.no_grad()
def embed(model, ld, device="cpu"):
    """-> X (n,d) float32 unit embeddings, y (n,) labels (-1 if unlabeled)."""
    model.eval().to(device); X, Y = [], []
    for x, y in ld: X.append(model(x.to(device)).cpu()); Y.append(torch.as_tensor(y))
    return torch.cat(X).numpy().astype("float32"), torch.cat(Y).numpy().astype("int32")

def save_ckpt(path, model, meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); torch.save(dict(state=model.state_dict(), **meta), path)

def load_ckpt(path, build, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False); m = build(ck["arch"], ck["d"]); m.load_state_dict(ck["state"]); return m, ck
