import copy, pytest, torch
from fedsparc.common.models import EmbedNet
from fedsparc.stage1.aggregation import fedavg, aggregate_by_family, AggregationError
from fedsparc.stage1.adabn import adabn, has_batchnorm

def entry(arch="tinycnn", d=16, n=10, seed=0, ah="a", ch="c"):
    torch.manual_seed(seed); m = EmbedNet(arch, d); return dict(state=m.state_dict(), arch=arch, d=d, anchor_hash=ah, class_hash=ch, n=n)

def test_weighted_average_exact():
    a, b = entry(n=30, seed=1), entry(n=10, seed=2); out, rep = fedavg([a, b])
    for k, v in out.items():
        if v.dtype.is_floating_point: assert torch.allclose(v, 0.75 * a["state"][k] + 0.25 * b["state"][k], atol=1e-6)
    assert rep["n"] == 40

def test_refuses_mixed_architecture_or_anchor():
    with pytest.raises(AggregationError): fedavg([entry(), entry(arch="resnet18")])
    with pytest.raises(AggregationError): fedavg([entry(), entry(ah="other")])
    with pytest.raises(AggregationError): fedavg([entry(), entry(d=32)])

def test_by_family_keeps_architectures_separate():
    out = aggregate_by_family([entry(seed=1), entry(seed=2), entry(arch="resnet18", seed=3), entry(arch="resnet18", seed=4)])
    assert set(out) == {"tinycnn", "resnet18"}

def test_adabn_sets_exact_target_statistics():
    torch.manual_seed(0); m = EmbedNet("tinycnn", 16); x = torch.randn(64, 3, 32, 32) * 2 + 3
    before = m.backbone.net[1].running_mean.clone()
    adabn(m, torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x), batch_size=16))
    bn = m.backbone.net[1]; assert not torch.allclose(bn.running_mean, before)
    with torch.no_grad(): feat = m.backbone.net[0](x); mean = feat.mean((0, 2, 3))
    assert torch.allclose(bn.running_mean, mean, atol=1e-4)                      # first BN sees exactly conv output of x
    assert not m.training and has_batchnorm(m)
