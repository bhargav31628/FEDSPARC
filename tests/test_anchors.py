import numpy as np, pytest
from fedsparc.common.anchors import etf_anchors, verify_etf, anchor_hash

@pytest.mark.parametrize("C,d", [(4, 16), (38, 128), (38, 512)])
def test_etf_geometry(C, d):
    A = etf_anchors(C, d); r = verify_etf(A)
    assert r["ok"], r
    assert np.allclose(np.linalg.norm(A, axis=1), 1, atol=1e-5)

def test_deterministic_and_hash():
    assert anchor_hash(etf_anchors(10, 32, 1)) == anchor_hash(etf_anchors(10, 32, 1))
    assert anchor_hash(etf_anchors(10, 32, 1)) != anchor_hash(etf_anchors(10, 32, 2))

def test_needs_enough_dims():
    with pytest.raises(ValueError): etf_anchors(10, 5)
