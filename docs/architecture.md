# FedSPARC architecture (v0.2)

```
 Jetson lab1 / lab2 (labelled)                 MacBook server                         Raspberry Pi farm1 / farm2 (unlabelled)
 ───────────────────────────                   ──────────────                         ─────────────────────────────────────
 Stage 1  teacher (ResNet-50)  ─ anchor CE ─┐
          student distillation ─ KD+feat+CE ─┼── student weights ──►  FedAvg per architecture ──► global student ──► download
                                             │                                                                    AdaBN on local images
 Stage 2  embeddings → class packets        │
          (n_c, sum_c) stochastic, bit-packed ──► ledger (lab, class, version)
                                                   exact retraction · grouping (N≥50) · pooling by addition
                                                   bit plan ◄── class demand (from farms)         ◄── pull pooled prototypes
 Stage 3                                                                                          EM: class shares π, group trust a, κ
                                                   retract ◄── votes ◄───────────────────────────  audit (leave-one-lab-out likelihood)
                                                                                                   retained classes (π ≥ δ/C) → predict
```

## Shared geometry
All labs and farms derive the **same ETF anchors** from `(C, d, anchor_seed)`. Packets and model files carry `anchor_hash` and the class list hash; the server answers HTTP 409 on a mismatch.

## Modes (the N variable)
| active labs N | mode | trust | why |
|---|---|---|---|
| N < 50 (`N_THR`) | HPDA | one weight per lab per class (M = N) | few labs: nothing to group, per-lab trust is exact |
| N ≥ 50 | GROUP | ≤ M groups + one quarantine group | free parameters and download stop growing with N |
Evidence: at N=2 both are identical (0.804 vs 0.803); the grouped version wins from ~20 labs (0.940 vs 0.907 at 20 labs, 20% swapped) and by 8 points on independent corruption at N=100/200.

## Algorithm changes vs the original deck (all found by testing)
1. Cold start ridge target 1/C (optional). 2. Missing-evidence guard (class with no packet → share 0). 3. δ default 0.02–0.1 chosen by validation, not 0.4.
4. Audit per contributor: group-relative screen + leave-one-out held-out likelihood vote (multiplier 1.0). 5. Demand floor 10% uniform (open: unseen classes still get few bits).
6. **κ estimated inside EM** (fixed κ=6 collapsed at d=256). 7. **Outlier quarantine in grouping** (independent bad labs hijacked the clusters: 0.34 → 0.97).
8. **Same initial weights for all students** (FedAvg of independent inits destroyed the model in the end-to-end test: 0.5 → 1.0).
9. N-adaptive mode switch (this release).

10. **Averaging every local epoch** instead of once: a single average erased the classes only one lab holds (see README, Federated rounds).

11. **Equal lab weights, logit adjustment, partial AdaBN, stepwise class selection**: see README, "Class imbalance, different labs, and new farms".

## Directory map
`common/` anchors, models, transforms, data · `stage1/` teachers, students, distillation, aggregation, federation (server-side rounds), adabn · `stage2/` quantization, packets/ledger, grouping ·
`stage3/` em, cold_start, class_selection, adaptation, audit · `devices/` server, jetson_lab, raspberry_farm · `communication/` schemas, api · `pipeline.py` the recurring loop on embeddings.
