import numpy as np, torch
from fedsparc.stage2.quantization import quantize, allocate, demand_floor
from fedsparc.stage2.packets import make_packet, read_packet, Ledger, importance_rule
from fedsparc.stage2.grouping import group, pool, unit
from fedsparc.stage3.em import em, predict
from fedsparc.stage3.cold_start import cold_start
from fedsparc.stage3.class_selection import retained
from fedsparc.common.anchors import etf_anchors

def test_quantizer_is_unbiased():
    rng = np.random.default_rng(0); s = rng.standard_normal((1, 256)); acc = np.mean([quantize(s, 4, rng) for _ in range(4000)], 0)
    assert np.abs(acc - s).max() < 0.05 * np.abs(s).max()

def test_packet_roundtrip_error_by_bits():
    rng = np.random.default_rng(1); X = unit(rng.standard_normal((200, 64))); y = rng.integers(0, 5, 200)
    S8, n8, d, C = read_packet(make_packet(X, y, 5, np.full(5, 8), rng)); truth = np.stack([X[y == c].sum(0) for c in range(5)])
    S4, *_ = read_packet(make_packet(X, y, 5, np.full(5, 4), rng))
    e8 = np.linalg.norm(S8 - truth) / np.linalg.norm(truth); e4 = np.linalg.norm(S4 - truth) / np.linalg.norm(truth)
    assert e8 < 0.02 and e4 < 0.3 and e8 < e4 and np.allclose(n8, np.bincount(y, minlength=5))

def test_allocation_budget_and_demand():
    rho = np.array([0.7, 0.1, 0.1, 0.1]); b = allocate(rho, 4); assert b.sum() == 16 and b[0] >= b[1] and b.min() >= 2
    assert demand_floor(rho).min() >= 0.1 / 4 - 1e-12

def test_retraction_is_exact():
    rng = np.random.default_rng(2); L = Ledger(6, 16); parts = []
    for j in range(5): S = rng.standard_normal((6, 16)); n = rng.integers(1, 9, 6).astype(float); L.add(f"l{j}", S, n); parts.append((S, n))
    St, nt = L.total(); S2, n2 = L.subtract_pool(St, nt, "l3"); L.retract("l3"); Sr, nr = L.total()
    assert np.abs(S2 - Sr).max() < 1e-12 and np.abs(n2 - nr).max() < 1e-12
    L.restore("l3"); assert np.abs(L.total()[0] - St).max() < 1e-12

def test_importance_rule_waits_for_sole_holder():
    n = np.array([[10., 0, 0], [10, 10, 5], [10, 10, 0]]); rho = np.array([0.2, 0.2, 0.6]); V, wait = importance_rule(n, rho, 3)
    assert wait[1] and V[1] > 1 / 3

def test_group_quarantines_outliers():
    rng = np.random.default_rng(3); C, d = 8, 32; base = unit(rng.standard_normal((C, d)))
    S = np.stack([unit(base + 0.05 * rng.standard_normal((C, d))) * 10 for _ in range(30)]); n = np.full((30, C), 10.)
    for j in (3, 17): S[j] = unit(rng.standard_normal((C, d))) * 10          # independent bad labs
    lab = group(S, n, 2); assert lab[3] == lab[17] == lab.max() and (lab[[0, 1, 2]] != lab.max()).all()

def test_em_recovers_shares_and_predicts():
    rng = np.random.default_rng(4); C, d, K = 10, 64, 2; A = etf_anchors(C, d)
    P = np.stack([unit(A + 0.3 * rng.standard_normal((C, d))) for _ in range(K)]); av = np.ones((K, C), bool)
    pi_true = np.zeros(C); pi_true[:4] = [0.4, 0.3, 0.2, 0.1]; y = rng.choice(C, 600, p=pi_true); z = unit(8 * P[0, y] + rng.standard_normal((600, d)))
    pi, a, kap = em(z, P, av); assert np.abs(pi - pi_true).sum() < 0.15 and (predict(z, P, av, pi, a, kap) == y).mean() > 0.95
    assert set(np.where(retained(pi, 0.05))[0]) == {0, 1, 2, 3}
    assert abs(cold_start(z, P, av).sum() - 1) < 1e-9

def test_adaptation_runs_and_lowers_loss():
    from fedsparc.common.models import EmbedNet
    from fedsparc.stage3.adaptation import adapt_epoch
    torch.manual_seed(0); C, d = 4, 16; A = etf_anchors(C, d); m = EmbedNet("tinycnn", d)
    x = torch.randn(64, 3, 32, 32); dl = torch.utils.data.DataLoader([((x[i], x[i] + 0.1 * torch.randn(3, 32, 32)), 0) for i in range(64)], batch_size=16)
    opt = torch.optim.SGD(m.parameters(), lr=0.05); protos = A; l = [adapt_epoch(m, dl, A, protos, np.ones(C, bool), opt, tau=0.0) for _ in range(4)]
    assert np.isfinite(l).all() and l[-1] <= l[0] + 1e-6
