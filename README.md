# FedSPARC

Federated domain adaptation for crop-disease recognition across heterogeneous devices: labs contribute **tiny quantized class packets** instead of data or models, the server keeps a **ledger with exact retraction**, and each farm runs **EM** to discover its own class mix and which contributors to trust, then audits, adapts and predicts.

* **Stage 1** shared ETF geometry → teacher (ResNet-50) → distilled student (MobileNet) → FedAvg per architecture → AdaBN on the farm
* **Stage 2** class packets (count, embedding sum) → stochastic-rounding quantizer → reverse water-filling → ledger → contributor grouping (N ≥ 50) → pooling by addition
* **Stage 3** EM (class shares, group trust, κ) → retained classes → audit/retraction → selective adaptation → prediction
* **Mode switch**: N < 50 labs → per-lab trust (FedHPDA mode, M=N); N ≥ 50 → grouped trust. One algorithm, one knob.

## Rig
MacBook (server) · 2× Jetson (labs, ResNet-50 teachers) · 2× Raspberry Pi (farms, MobileNet students). See `docs/setup.md`.

## Quick start (no hardware, 2 minutes)
```bash
pip install -r requirements.txt
python -m pytest -q tests                                              # 25 tests incl. a full HTTP flow with tiny models
python scripts/evaluate.py --synthetic N=100,bad_frac=0.2,bad_kind=mixed --seeds 3
python scripts/run_synthetic_suite.py --worlds 120 --part 0 --parts 1   # random worlds -> results/*.csv
python scripts/run_synthetic_suite.py --summarize
```

## Status (honest)
| piece | status |
|---|---|
| Stage 2/3 mechanisms, audit, grouping, mode switch | tested on synthetic worlds (`results/`), unit tests green |
| Stage 1 (anchors, distillation, FedAvg, AdaBN) | unit + end-to-end tested with tiny CNNs on generated images; **not yet on ResNet-50/MobileNet with real leaves** |
| Server, lab and farm runtimes | tested over real HTTP with tiny models; **not yet on Jetson/Pi hardware** |
| SPC and weak-strong adaptation | implemented, unit-run only, **no real-data evidence** |
| Real-embedding evaluation | next (docs/experiments.md E2) |
Synthetic data follows the model FedSPARC assumes, so synthetic scores are a best case, not proof on real leaves.

## Layout
`configs/` experiment, devices, class mapping · `fedsparc/` library (see docs/architecture.md) · `scripts/` CLI entry points · `tests/` · `docs/` · `notebooks/` Colab Stage 1 · `datasets/`, `checkpoints/`, `results/`.
