# Results

Raw outputs (`*.csv`, logs) are not committed (see `.gitignore`); this file records what was run and what came out, so the numbers quoted in `docs/` can be checked.

**Everything below is synthetic.** The synthetic worlds follow the model FedSPARC assumes, so these are a best case, not evidence on real leaves or on the Jetson/Pi rig (E2/E3 in `docs/experiments.md` are still to do).

Run on: FedSPARC v0.2 (commit `5847c30`), Python 3.11, Windows, CPU only, 2026-12-19.

---

## E1 Synthetic stress suite (120 random worlds)

```bash
python scripts/run_synthetic_suite.py --worlds 120 --part P --parts 8   # P = 0..7, run in parallel
python scripts/run_synthetic_suite.py --summarize
```
World `i` uses seed `1000 + i`, so the run is reproducible. Total compute ≈ 57 CPU-minutes.

Random N ∈ {2..150}, C ∈ {12, 20, 38, 60}, d ∈ {64, 128}, 1–6 domains, 0–30 % corrupted labs (swap / noise / sensor / mixed).
76 worlds ran in HPDA mode (N < 50), 44 in group mode (N ≥ 50). 72 worlds contained corrupted labs (907 bad labs in total).

### Mean accuracy over farms

| method | all (120) | N < 50 (76) | N ≥ 50 (44) |
|---|---|---|---|
| **FedSPARC v2** | **0.932** | 0.897 | **0.993** |
| FedHPDA (per-lab trust, FP32) | 0.929 | 0.897 | 0.985 |
| oracle (clean labs only) | 0.918 | 0.901 | 0.947 |
| single pool + EM (PADA-like) | 0.793 | 0.759 | 0.851 |
| FedProto-like | 0.721 | 0.693 | 0.769 |
| KD3A-like | 0.663 | 0.625 | 0.728 |
| FedPALS-like (true shares) | 0.617 | 0.600 | 0.647 |

### FedSPARC v2 minus each baseline (paired over the 120 worlds)

| vs | mean diff | wins | losses | Wilcoxon p |
|---|---|---|---|---|
| FedProto-like | +0.211 | 81 % | 3 % | 6.5e-20 |
| single pool + EM | +0.140 | 76 % | 4 % | 2.8e-17 |
| KD3A-like | +0.269 | 81 % | 4 % | 1.1e-19 |
| FedPALS-like | +0.315 | 90 % | 2 % | 6.7e-21 |
| FedHPDA | +0.003 | 17 % | 3 % | 0.13 (not significant) |
| oracle (clean labs only) | +0.015 | 28 % | 12 % | 0.075 (not significant) |

(win / loss = difference above / below ±0.005)

### Reading
* Clear, significant margin over the prototype-averaging and single-pool baselines.
* **No significant gain over FedHPDA overall.** Below 50 labs FedSPARC *is* FedHPDA (same mode), so they tie by construction; the gain is in group mode (0.993 vs 0.985).
* With no corrupted labs (48 worlds) FedSPARC, FedHPDA and the oracle are identical (0.891).
* The audit retracted 252 labs across the suite vs 907 corrupted labs present. The CSV does not record *which* labs were retracted, so audit precision/recall cannot be computed from it.
* "oracle (clean labs only)" scores below FedSPARC in group mode: for ≥ 50 clean labs it uses fixed groups (`lab % 6`), so it is not an upper bound there.

---

## Mode check: grouped trust vs per-lab trust (docs/architecture.md claim)

Same synthetic worlds (default settings in `fedsparc/common/synthetic.py`, 10 seeds), FedSPARC pipeline run twice per world: grouping forced on (`n_thr=1`) and off (`n_thr` = ∞).

| setting | grouped | per-lab (HPDA) | docs say |
|---|---|---|---|
| N = 20, 20 % swapped labels | **0.974** | 0.925 | 0.940 vs 0.907 |
| N = 2, no corruption | 0.500 | 0.500 | 0.804 vs 0.803 |

* N = 20: grouped trust won on **10 / 10** seeds; direction matches the docs, gap is larger here (+0.049 vs +0.033).
* N = 2: identical results as claimed (with 2 labs there is nothing to group), but **absolute accuracy ≈ 0.50, not ≈ 0.80**. The docs' figure must come from world settings other than the defaults; those settings should be written down so it can be reproduced.

Per-seed values

| seed | N=20 grouped | N=20 per-lab | N=2 |
|---|---|---|---|
| 0 | 0.9986 | 0.9503 | 0.4853 |
| 1 | 0.9939 | 0.9714 | 0.4161 |
| 2 | 0.9919 | 0.9006 | 0.4267 |
| 3 | 0.9381 | 0.9189 | 0.5281 |
| 4 | 0.9586 | 0.9419 | 0.6064 |
| 5 | 0.9794 | 0.8833 | 0.4708 |
| 6 | 0.9950 | 0.9508 | 0.4558 |
| 7 | 0.9397 | 0.8756 | 0.5683 |
| 8 | 0.9800 | 0.9622 | 0.4603 |
| 9 | 0.9622 | 0.8939 | 0.5808 |

---

## Not yet run
* Unit tests (`pytest`): need `fastapi`, `torchvision`, `httpx`, which were not installed for this run.
* E2 real embeddings (PlantVillage / PlantDoc), E3 hardware rig, E4 virtual contributors.
