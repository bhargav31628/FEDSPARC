"""AdaBN (deck slide 11): re-estimate BatchNorm running mean/variance on the farm's UNLABELED images; weights stay fixed."""
import torch, torch.nn as nn

def has_batchnorm(model): return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())

@torch.no_grad()
def adabn(model, loader, device="cpu", max_batches=None):
    """loader yields images (or (images, _)). Uses cumulative averaging (momentum=None) so the result is the exact mean over the calibration set."""
    if not has_batchnorm(model): raise ValueError("AdaBN needs BatchNorm layers (LayerNorm/GroupNorm need another method)")
    model.to(device).eval(); bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns: m.reset_running_stats(); m.momentum = None; m.train()          # only BN layers in train mode
    seen = 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches: break
        x = b[0] if isinstance(b, (list, tuple)) else b; model(x.to(device)); seen += len(x)
    for m in bns: m.momentum = 0.1; m.eval()
    return dict(bn_layers=len(bns), images=seen)
