"""Class imbalance, lab weighting, stepwise class selection and farm self-training."""
import numpy as np, pytest, torch
from fedsparc.common.anchors import etf_anchors
from fedsparc.common.models import EmbedNet
from fedsparc.stage1.aggregation import AggregationError, lab_weights
from fedsparc.stage1.balance import ABSENT, log_prior
from fedsparc.stage1.distillation import distill_losses
from fedsparc.stage3.class_selection import select_classes
from fedsparc.stage3.self_training import farm_prototypes, pick_confident, unit

def test_log_prior_values_and_absent_classes():
    p = log_prior([0] * 90 + [1] * 10, 3); assert torch.allclose(p[:2], torch.log(torch.tensor([0.9, 0.1]))) and p[2] == ABSENT
    assert torch.equal(log_prior([0, 0, 1], 3, 0.0), torch.tensor([0.0, 0.0, ABSENT]))

def test_absent_class_gets_no_gradient():
    """The lab must not push down a class it has never seen: plain cross-entropy does, the balanced loss does not."""
    y = torch.tensor([0, 1, 0]); prior = log_prior(y, 4); g = {}
    for name, pr in (("plain", None), ("balanced", prior)):
        s = torch.randn(3, 4, requires_grad=True); kd, _, anc = distill_losses(torch.ones(3, 2), torch.ones(3, 2), torch.randn(3, 4), s, y, 2.0, pr); (kd + anc).backward(); g[name] = s.grad[:, 2:].abs().sum()
    assert g["plain"] > 1e-3 and g["balanced"] < 1e-6

def test_balanced_training_rescues_the_small_class():
    torch.manual_seed(0); n = [1000, 20]; X = torch.cat([torch.randn(n[0], 2) + torch.tensor([1.0, 0]), torch.randn(n[1], 2) - torch.tensor([1.0, 0])]); y = torch.tensor([0] * n[0] + [1] * n[1])
    Xt = torch.randn(4000, 2) - torch.tensor([1.0, 0]); rec = {}
    for name, pr in (("plain", torch.zeros(2)), ("balanced", log_prior(y, 2))):
        m = torch.nn.Linear(2, 2); o = torch.optim.LBFGS(m.parameters(), max_iter=100)
        def f(): o.zero_grad(); l = torch.nn.functional.cross_entropy(m(X) + pr, y); l.backward(); return l
        o.step(f); rec[name] = (m(Xt).argmax(1) == 1).float().mean().item()
    assert rec["balanced"] > 0.7 > rec["plain"] + 0.2

def test_lab_weights():
    assert lab_weights([300, 100], "photos") == [0.75, 0.25] and lab_weights([300, 100], "equal") == [0.5, 0.5]
    a, b = lab_weights([900, 100], "sqrt"); assert abs(a - 0.75) < 1e-9 and abs(a + b - 1) < 1e-9
    with pytest.raises(AggregationError): lab_weights([1], "typo")

def farm(C=20, d=64, here=(1, 4, 7, 9), n=60, noise=0.12, seed=0):
    r = np.random.default_rng(seed); P = np.stack([etf_anchors(C, d, 0)] * 2).astype(float); y = np.repeat(here, n); Z = unit(P[0][y] + noise * r.normal(size=(len(y), d))); return Z, y, P, np.ones((2, C), bool)

def test_select_classes_finds_the_farms_classes():
    Z, y, P, av = farm(); keep, pi, a, k = select_classes(Z, P, av); assert set(np.where(keep)[0]) == set(y.tolist()) and pi[~keep].sum() == 0 and abs(pi.sum() - 1) < 1e-9

def test_pick_confident_covers_every_predicted_class():
    q = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.45, 0.55]]); i, y = pick_confident(q, 0.5); assert sorted(i.tolist()) == [0, 1, 4] and sorted(y.tolist()) == [0, 0, 1]

def test_farm_prototypes_move_toward_the_farm_and_stay_unit():
    Z, y, P, av = farm(); av[1, 4] = False; P2 = farm_prototypes(Z, P, av, np.arange(len(y)), y, 0.5); m = unit(Z[y == 4].mean(0))
    assert P2[0, 4] @ m > P[0, 4] @ m and np.allclose(P2[1, 4], P[1, 4]) and np.allclose(np.linalg.norm(P2, axis=-1), 1)

def test_partial_adabn_is_between_lab_and_farm():
    from fedsparc.stage1.adabn import adabn
    x = torch.randn(64, 3, 32, 32) * 2 + 3; ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x), batch_size=16); v = {}
    for s in (0.0, 0.25, 1.0): torch.manual_seed(0); m = EmbedNet("tinycnn", 16); adabn(m, ld, strength=s); v[s] = m.backbone.net[1].running_mean.clone()
    assert torch.allclose(v[0.0], torch.zeros_like(v[0.0])) and torch.allclose(v[0.25], 0.25 * v[1.0], atol=1e-5)

def test_self_training_runs_and_leaves_the_original_model_alone():
    from fedsparc.stage3.self_training import adapt
    torch.manual_seed(0); m = EmbedNet("tinycnn", 16); X = torch.randn(40, 3, 32, 32); P = np.stack([etf_anchors(6, 16, 0)] * 2).astype(float); before = {k: v.clone() for k, v in m.state_dict().items()}
    ld = lambda i, y: torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[torch.as_tensor(i)], torch.as_tensor(y)), batch_size=8)
    def E(net):
        with torch.no_grad(): return net.eval()(X).numpy()
    P[:, 0], P[:, 1] = E(m)[0], E(m)[1]                        # two prototypes the photos really match, so there is something to learn
    n, st = adapt(m, E, ld, P, np.ones((2, 6), bool), etf_anchors(6, 16, 0), rounds=2, log=lambda s: None)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items()) and any(not torch.equal(before[k], v) for k, v in n.state_dict().items()) and st["pi"][~st["keep"]].sum() == 0
