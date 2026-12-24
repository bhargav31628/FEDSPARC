# Experiment protocol

All numbers below are produced by scripts in this repo and saved in `results/`. Report mean over seeds and paired tests, never single runs.

## E0 Unit tests (must be green before anything else)
`python -m pytest -q tests` (30 tests: anchors, distillation, FedAvg, AdaBN, quantizer, ledger exactness, grouping, EM, full HTTP flow, federated rounds).

## E1 Synthetic stress suite (done, no hardware)
`python scripts/run_synthetic_suite.py --worlds 120 --part 0 --parts 2` (run two parts in parallel) then `--summarize`.
Random N ∈ {2..150}, classes ∈ {12..60}, d ∈ {64,128}, 1–6 domains, random shift/encoder offset/private shift, 0–30% corrupted labs (swap coordinated/independent, label noise, sensor fault).
Baselines: FedProto-like, single pool + EM (PADA-like), KD3A-like, FedPALS-like (true shares), FedHPDA, oracle. Caveat: synthetic data follows the model FedSPARC assumes.

## E2 Real embeddings, no rig (do next, Mac only)
Extract embeddings of PlantVillage / PlantDoc with a pretrained backbone (`jetson_lab embed`), split into labs/farms (`split_dataset.py`), then `python scripts/evaluate.py --labs ... --farms ... --classes 38`. First test that can break the mixture assumption.

## E3 The rig (2 Jetsons + 2 Pis + Mac)
Per round log: bytes up/down, accuracy per farm, EM share error vs `farmN_labeled`, AdaBN on/off, audit votes, latency per device (`benchmark_device.py`), energy if a USB power meter is available.
Ablations: HPDA mode (M=N) vs group mode (force `n_threshold: 1` with 2 labs), bits 2/4/8, with/without water-filling, with/without AdaBN, with a deliberately corrupted lab (swap labels on Jetson 2) to exercise retraction.

## E4 Virtual contributors
Two labs cannot show the audit (needs peers). On the Jetsons, split each lab's data into 10–25 virtual labs (own packet each, some corrupted) to reach N≥20–50 and test the audit and grouping on real features.

## Reporting checklist
mean ± sd over ≥10 seeds · paired Wilcoxon · bytes · what was tuned with ground truth (audit multiplier, screen cutoff) · limits: audit needs an honest majority and N≥~20; retraction cleans the ledger, not an already-adapted consumer.
