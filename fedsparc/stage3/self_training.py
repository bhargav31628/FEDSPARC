"""Farm-side adaptation (partial, source-free): the student learns from the farm's own UNLABELLED photos. No labels are used and no photo leaves the farm.

Each round:
  1. embed all farm photos and let EM decide which classes are here, their shares and the trust in each lab
  2. take the most confident photos of EVERY kept class (so big classes cannot crowd out small ones) as pseudo-labels
  3. train the student to give the same answer on strongly distorted copies of those photos
  4. move the class prototypes part of the way toward the farm's own confident photos
Only classes kept in step 1 can be predicted or trained, which is what makes the adaptation partial."""
import copy
import numpy as np, torch, torch.nn.functional as F
from .class_selection import select_classes
from .em import posterior

def unit(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)

def pick_confident(q, share):
    """Per predicted class, the `share` most confident photos (at least 1). -> indices, labels."""
    y, conf = q.argmax(1), q.max(1); idx = []
    for c in np.unique(y):
        i = np.where(y == c)[0]; idx.append(i[np.argsort(-conf[i], kind="stable")][: max(1, int(np.ceil(share * len(i))))])
    idx = np.concatenate(idx); return idx, y[idx]

def farm_prototypes(Z, P, avail, idx, y, mix):
    """Move each lab prototype toward the mean of the farm's confident photos of that class."""
    P2 = P.copy()
    for c in np.unique(y):
        m = unit(Z[idx[y == c]].mean(0)); k = avail[:, c]; P2[k, c] = unit((1 - mix) * P[k, c] + mix * m)
    return P2

def adapt(model, embed_all, strong_loader, P, avail, anchors, rounds=5, lr=2e-4, share=(0.4, 0.8), mix=0.5, thr=0.3, device="cpu", log=print):
    """embed_all(model) -> (n, d) unit embeddings of every farm photo, in order.
    strong_loader(idx, y) -> batches (distorted photo, pseudo-label) of the chosen photos.
    `share` grows from the first to the last round: start with only the surest photos. BatchNorm statistics stay fixed. Returns (adapted copy, EM state on its embeddings)."""
    m = copy.deepcopy(model).to(device); A = torch.as_tensor(anchors, device=device, dtype=torch.float32); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); P0 = P; Pt = P; state = None
    for r in range(rounds + 1):
        Z = embed_all(m).astype(np.float64); keep, pi, a, kap = select_classes(Z, Pt, avail, thr); av = avail & keep[None]
        state = dict(P=Pt, avail=av, pi=pi, a=a, kap=kap, keep=keep)
        if r == rounds: break
        q = posterior(Z, Pt, av, pi, a, kap); s = share[0] + (share[1] - share[0]) * r / max(rounds - 1, 1); idx, y = pick_confident(q, s)
        n = np.bincount(y, minlength=avail.shape[1]); adj = torch.full((len(n),), -1e4, device=device); have = torch.as_tensor(n > 0, device=device)
        adj[have] = torch.log(torch.as_tensor(n[n > 0] / n.sum(), device=device, dtype=torch.float32))          # same class balancing as in the labs
        m.train()
        for b in m.modules():
            if isinstance(b, torch.nn.modules.batchnorm._BatchNorm): b.eval()
        tot = cnt = 0
        for x, yb in strong_loader(idx, y):
            x, yb = x.to(device), torch.as_tensor(yb, device=device).long(); loss = F.cross_entropy(m.logits(m(x), A) + adj, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item() * len(yb); cnt += len(yb)
        if mix > 0: Pt = farm_prototypes(Z, P0, avail, idx, y, mix)
        log(f"[farm] self-training {r + 1}/{rounds}: {int(keep.sum())} classes kept, learned from {len(idx)} of {len(Z)} photos, loss {tot / max(cnt, 1):.3f}")
    return m, state
