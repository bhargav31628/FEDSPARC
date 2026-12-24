"""Teacher -> student distillation (deck slide 9): L = alpha*L_KD + beta*L_feat + gamma*L_anchor."""
import torch, torch.nn.functional as F

def distill_losses(zt, zs, logit_t, logit_s, y, T=2.0, prior=None):
    """With `prior` (stage1/balance.py), KD compares only the classes this lab has, and the anchor loss is logit-adjusted."""
    anchor = F.cross_entropy(logit_s if prior is None else logit_s + prior, y)
    if prior is not None: have = prior > -1e3; logit_t, logit_s = logit_t[:, have], logit_s[:, have]
    kd = (T ** 2) * F.kl_div(F.log_softmax(logit_s / T, -1), F.softmax(logit_t / T, -1), reduction="batchmean")
    feat = (1 - (zt * zs).sum(-1)).mean()
    return kd, feat, anchor

def distill_epoch(teacher, student, loader, anchors, opt, device="cpu", alpha=1.0, beta=1.0, gamma=1.0, T=2.0, amp=False, prior=None):
    teacher.eval().to(device); student.train().to(device); A = torch.as_tensor(anchors, device=device); tot = dict(kd=0., feat=0., anchor=0., n=0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")          # fp16 gradients underflow without it
    prior = None if prior is None else prior.to(device)
    for p in teacher.parameters(): p.requires_grad_(False)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad(): zt = teacher(x); lt = teacher.logits(zt, A)          # stop teacher gradients
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=amp and device == "cuda"):
            zs = student(x); ls = student.logits(zs, A); kd, feat, anc = distill_losses(zt, zs, lt, ls, y, T, prior)
            loss = alpha * kd + beta * feat + gamma * anc
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        b = len(y); tot["kd"] += kd.item() * b; tot["feat"] += feat.item() * b; tot["anchor"] += anc.item() * b; tot["n"] += b
    return {k: tot[k] / tot["n"] for k in ("kd", "feat", "anchor")}
