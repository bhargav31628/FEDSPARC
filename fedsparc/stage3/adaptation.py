"""Selective adaptation on retained classes (deck slides 48-51): SPC loss + weak-strong consistency. NOT validated on real data yet."""
import numpy as np, torch, torch.nn.functional as F

def spc_loss(z, protos, pseudo, conf, tau=0.9):
    """Self-prototype consistency: pull confident embeddings toward the pooled prototype of their pseudo-class."""
    m = conf >= tau
    return (1 - (z[m] * protos[pseudo[m]]).sum(-1)).mean() if m.any() else z.sum() * 0

def weak_strong_loss(model, A, xw, xs, retained_mask, tau=0.9):
    """FixMatch-style: confident weak-view prediction (restricted to retained classes) supervises the strong view."""
    with torch.no_grad():
        lw = model.logits(model(xw), A).masked_fill(~retained_mask[None], -1e4); p = F.softmax(lw, -1); conf, y = p.max(-1)
    ls = model.logits(model(xs), A).masked_fill(~retained_mask[None], -1e4); m = conf >= tau
    return (F.cross_entropy(ls[m], y[m]) if m.any() else ls.sum() * 0), m.float().mean().item()

def adapt_epoch(model, loader, anchors, protos, retained_mask, opt, device="cpu", lam_spc=1.0, lam_ws=1.0, tau=0.9, freeze_bn=True):
    """loader yields ((weak, strong), _) on unlabeled farm images. BN statistics stay as AdaBN set them when freeze_bn."""
    model.to(device).train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
    A = torch.as_tensor(anchors, device=device); P = torch.as_tensor(protos, device=device, dtype=torch.float32); rm = torch.as_tensor(retained_mask, device=device)
    tot = n = 0
    for (xw, xs), _ in loader:
        xw, xs = xw.to(device), xs.to(device); lws, frac = weak_strong_loss(model, A, xw, xs, rm, tau)
        with torch.no_grad():
            lg = model.logits(model(xw), A).masked_fill(~rm[None], -1e4); conf, ps = F.softmax(lg, -1).max(-1)
        loss = lam_ws * lws + lam_spc * spc_loss(model(xs), P, ps, conf, tau)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item() * len(xw); n += len(xw)
    return tot / max(n, 1)
