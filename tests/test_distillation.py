import torch
from fedsparc.common.anchors import etf_anchors
from fedsparc.common.models import EmbedNet
from fedsparc.stage1.teachers import train_teacher
from fedsparc.stage1.students import build_student
from fedsparc.stage1.distillation import distill_epoch, distill_losses

def toy_loader(C=4, n=96, seed=0):
    g = torch.Generator().manual_seed(seed); y = torch.arange(n) % C
    x = torch.randn(n, 3, 32, 32, generator=g) * 0.3 + 1.5 * y.view(-1, 1, 1, 1).float()   # class = brightness
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=32, shuffle=True)

def test_teacher_learns_then_student_distills():
    C, d = 4, 16; A = etf_anchors(C, d); dl = toy_loader(C); torch.manual_seed(0)
    teacher = EmbedNet("tinycnn", d); train_teacher(teacher, dl, A, epochs=25, lr=1e-2, log=lambda *a: None)
    from fedsparc.stage1.teachers import evaluate_anchor_acc
    assert evaluate_anchor_acc(teacher, dl, A) > 0.9
    student = build_student("tinycnn", d); opt = torch.optim.AdamW(student.parameters(), lr=5e-3); first = None
    for ep in range(25):
        l = distill_epoch(teacher, student, dl, A, opt)
        first = first or l
    assert l["feat"] < first["feat"] and evaluate_anchor_acc(student, dl, A) > 0.85
    assert all(not p.requires_grad for p in teacher.parameters())            # teacher gradients are stopped

def test_losses_zero_when_identical():
    z = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1); lg = torch.randn(8, 4); y = torch.randint(0, 4, (8,))
    kd, feat, _ = distill_losses(z, z, lg, lg, y); assert kd.abs() < 1e-5 and feat.abs() < 1e-5
