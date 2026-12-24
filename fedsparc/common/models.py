"""Backbones + shared-space embedding wrapper. Every model outputs a unit-norm d-dim embedding z and anchor logits s * z @ A^T."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F

ARCHS = ["tinycnn", "resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0", "densenet121", "ghostnet"]

class TinyCNN(nn.Module):
    """Small BatchNorm CNN for tests and CPU smoke runs."""
    def __init__(self, width=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1), nn.BatchNorm2d(width), nn.ReLU(),
                                 nn.Conv2d(width, 2 * width, 3, 2, 1), nn.BatchNorm2d(2 * width), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = 2 * width
    def forward(self, x): return self.net(x)

def make_backbone(arch, pretrained=False):
    """Returns (module producing a flat feature vector, feature dim). pretrained=True downloads ImageNet weights on first use."""
    if arch == "tinycnn": m = TinyCNN(); return m, m.out_dim
    if arch == "ghostnet":
        import timm; m = timm.create_model("ghostnet_100", pretrained=pretrained, num_classes=0); return m, m.num_features
    import torchvision as tv
    if pretrained and sys.platform == "darwin":                # python.org Python on a Mac has no root certificates for the download
        import certifi; os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    m = tv.models.get_model(arch, weights="DEFAULT" if pretrained else None)
    if arch.startswith("resnet"): dim = m.fc.in_features; m.fc = nn.Identity()
    elif arch.startswith("mobilenet"): dim = [l for l in m.classifier if isinstance(l, nn.Linear)][0].in_features; m.classifier = nn.Identity()
    elif arch.startswith("efficientnet"): dim = m.classifier[-1].in_features; m.classifier = nn.Identity()
    elif arch.startswith("densenet"): dim = m.classifier.in_features; m.classifier = nn.Identity()
    else: raise ValueError(f"unknown arch {arch}")
    return m, dim

class EmbedNet(nn.Module):
    """backbone -> Linear(d) -> L2 normalise. `logits(z, A)` are the cosine logits s * z A^T used by every Stage-1 loss."""
    def __init__(self, arch, d, pretrained=False, scale=16.0):
        super().__init__()
        self.arch, self.d = arch, d; self.backbone, fd = make_backbone(arch, pretrained)
        self.proj = nn.Linear(fd, d); self.scale = scale
    def forward(self, x): return F.normalize(self.proj(self.backbone(x)), dim=-1)
    def logits(self, z, A): return self.scale * z @ A.t()

def count_params(m): return sum(p.numel() for p in m.parameters())
