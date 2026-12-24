"""Architecture-wise FedAvg (deck slides 10, 14-16): average only parameter-compatible students, weighted by sample count."""
import torch

class AggregationError(Exception): pass

def validate(models):
    """models: list of dict(state=state_dict, arch, d, anchor_hash, class_hash, n). Raises AggregationError on any mismatch."""
    ref = models[0]
    for m in models[1:]:
        for key in ("arch", "d", "anchor_hash", "class_hash"):
            if m[key] != ref[key]: raise AggregationError(f"mismatch in {key}: {ref[key]!r} vs {m[key]!r}")
        if set(m["state"]) != set(ref["state"]): raise AggregationError("different parameter names")
        for k, v in m["state"].items():
            if v.shape != ref["state"][k].shape: raise AggregationError(f"shape mismatch for {k}")
    if any(m["n"] <= 0 for m in models): raise AggregationError("every contributor needs n > 0")

def check_update(state, ref):
    """Reject a client's weights unless they have exactly the global model's parameters: same names, shapes, dtypes, and no NaN/inf."""
    if set(state) != set(ref):
        raise AggregationError(f"different parameter names (missing {sorted(set(ref) - set(state))[:3]}, unexpected {sorted(set(state) - set(ref))[:3]})")
    for k, r in ref.items():
        v = state[k]
        if not torch.is_tensor(v) or v.shape != r.shape: raise AggregationError(f"shape mismatch for {k}: {tuple(getattr(v, 'shape', ()))} vs {tuple(r.shape)}")
        if v.dtype != r.dtype: raise AggregationError(f"dtype mismatch for {k}: {v.dtype} vs {r.dtype}")
        if v.dtype.is_floating_point and not torch.isfinite(v).all(): raise AggregationError(f"NaN or infinity in {k}: training diverged, lower the learning rate")

def lab_weights(ns, how="photos"):
    """Share of each lab in the average: photos = n_j / N (classic FedAvg), sqrt = softened, equal = 1 / labs."""
    if how not in ("photos", "sqrt", "equal"): raise AggregationError(f"unknown weighting {how!r}: use photos, sqrt or equal")
    w = [dict(photos=float(n), sqrt=float(n) ** 0.5, equal=1.0)[how] for n in ns]; return [x / sum(w) for x in w]

def fedavg(models, weighting="photos"):
    """theta_G = sum_j w_j theta_j, with w_j from lab_weights. Integer buffers (num_batches_tracked) are summed. Returns (state_dict, report)."""
    validate(models); N = sum(m["n"] for m in models); w = lab_weights([m["n"] for m in models], weighting); out = {}
    for k, v0 in models[0]["state"].items():
        if v0.dtype.is_floating_point: out[k] = sum(m["state"][k].double() * wj for m, wj in zip(models, w)).to(v0.dtype)
        else: out[k] = sum(m["state"][k] for m in models)
    ref = models[0]
    return out, dict(arch=ref["arch"], d=ref["d"], anchor_hash=ref["anchor_hash"], class_hash=ref["class_hash"], n=int(N), contributors=len(models), weights=[round(x, 4) for x in w])

def aggregate_by_family(models):
    """Group by architecture and aggregate each family separately; never mixes architectures."""
    fam = {}
    for m in models: fam.setdefault(m["arch"], []).append(m)
    return {a: fedavg(ms) for a, ms in fam.items()}

def anchor_alignment(model, loader, anchors, device="cpu"):
    """Mean cosine between embeddings and their true-class anchor (post-aggregation check)."""
    model.eval().to(device); A = torch.as_tensor(anchors, device=device); s = n = 0
    with torch.no_grad():
        for x, y in loader:
            z = model(x.to(device)); s += (z * A[y.to(device)]).sum(-1).sum().item(); n += len(y)
    return s / max(n, 1)
