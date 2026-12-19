import pytest, torch
from fedsparc.common.models import EmbedNet, count_params
from fedsparc.stage1.adabn import has_batchnorm

@pytest.mark.parametrize("arch,maxm", [("resnet18", 13), ("resnet50", 27), ("mobilenet_v2", 5), ("mobilenet_v3_small", 3.5), ("efficientnet_b0", 6)])
def test_real_backbones_output_unit_embeddings(arch, maxm):
    m = EmbedNet(arch, 256).eval(); x = torch.randn(2, 3, 224, 224)
    with torch.no_grad(): z = m(x)
    assert z.shape == (2, 256) and torch.allclose(z.norm(dim=-1), torch.ones(2), atol=1e-4)
    assert has_batchnorm(m) and count_params(m) / 1e6 < maxm + 3
