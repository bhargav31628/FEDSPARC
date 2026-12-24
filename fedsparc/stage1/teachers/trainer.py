"""Teacher training with the anchor cross-entropy (deck slide 8): L = CE(softmax(s * z A^T), y)."""
import torch, torch.nn.functional as F

def evaluate_anchor_acc(model, loader, anchors, device="cpu"):
    model.eval(); A = torch.as_tensor(anchors, device=device); ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            z = model(x.to(device)); ok += (model.logits(z, A).argmax(1).cpu() == y).sum().item(); n += len(y)
    return ok / max(n, 1)

def train_teacher(model, loader, anchors, epochs=5, lr=1e-3, device="cpu", amp=False, val_loader=None, log=print, prior=None):
    """prior: offsets from stage1/balance.py (None = plain cross-entropy)."""
    model.to(device); A = torch.as_tensor(anchors, device=device)
    adj = 0.0 if prior is None else prior.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda"); hist = []
    for ep in range(epochs):
        model.train(); tot = cnt = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=amp and device == "cuda"):
                loss = F.cross_entropy(model.logits(model(x), A) + adj, y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); cnt += len(y)
        va = evaluate_anchor_acc(model, val_loader, anchors, device) if val_loader else None
        hist.append(dict(epoch=ep, loss=tot / cnt, val_acc=va)); log(f"[teacher] epoch {ep+1}/{epochs} loss {tot/cnt:.4f}" + (f" val {va:.3f}" if va is not None else ""))
    return hist
