# FedSPARC

Federated domain adaptation for crop-disease recognition across heterogeneous devices: labs contribute **tiny quantized class packets** instead of data or models, the server keeps a **ledger with exact retraction**, and each farm runs **EM** to discover its own class mix and which contributors to trust, then audits, adapts and predicts.

* **Stage 1** shared ETF geometry → teacher (ResNet-18 on lab 1, ResNet-50 on lab 2) → each lab trains MobileNetV2 **and** MobileNetV3-Small in federated rounds → FedAvg per architecture on the Mac → AdaBN on the farm
* **Stage 2** class packets (count, embedding sum) → stochastic-rounding quantizer → reverse water-filling → ledger → contributor grouping (N ≥ 50) → pooling by addition
* **Stage 3** EM (class shares, group trust, κ) → retained classes → audit/retraction → selective adaptation → prediction
* **Mode switch**: N < 50 labs → per-lab trust (FedHPDA mode, M=N); N ≥ 50 → grouped trust. One algorithm, one knob.

## Rig
MacBook (server) · 2× Jetson (labs, one teacher and two students each) · 2× Raspberry Pi (farms, MobileNet students). See `docs/setup.md`.

## Quick start (no hardware, 2 minutes)
```bash
pip install -r requirements.txt
python -m pytest -q tests                                              # 39 tests incl. the full 2-lab, 2-student federated run
python scripts/evaluate.py --synthetic N=100,bad_frac=0.2,bad_kind=mixed --seeds 3
python scripts/run_synthetic_suite.py --worlds 120 --part 0 --parts 1   # random worlds -> results/*.csv
python scripts/run_synthetic_suite.py --summarize
```

## Federated rounds
Per architecture, independently: the Mac hands out global model r-1 → both Jetsons train it on their private photos → they upload weights → the Mac averages them, weighted by photo count → global r. V2 is only ever averaged with V2, and V3-Small with V3-Small; an update with other parameter names, shapes, anchors or classes is refused.
Server logic: `fedsparc/stage1/federation.py`. Client loop: `fedsparc/devices/jetson_lab.py`. Settings: `federated:` in `configs/experiment.yaml`.
Student **weights** leave the labs every round; photos and teachers never do. Weights are sent unencrypted over HTTP, so use a private network.

## Class imbalance, different labs, and new farms
| problem | what the code does | setting |
|---|---|---|
| A 5000-photo class crowds out a 300-photo class | logit adjustment in the teacher and student losses | `stage1.balance` |
| A lab teaches "never" for classes it does not have | those classes are left out of that lab's losses | same |
| The lab with more photos drowns out the other one | every lab counts the same in the average | `federated.weighting` |
| Classic AdaBN takes over a small farm's odd statistics | only a quarter of the way | `stage3.adabn_strength` |
| A farm has only some of the classes | classes are dropped in steps, and only kept ones are predicted | `stage3.class_threshold` |

Farms are never seen before deployment: their photos arrive unlabelled, stay on the Pi, and are used only there. `stage3.self_train` (fine-tuning on them) is experimental and off.
Development check (EfficientNet-Lite0 as teacher and student, 112 px, 4319 training photos, 1 seed, old method -> new method): clean farm 48.6% -> 65.3%, field farm 20.3% -> 60.3%. The settings were chosen on these same farms, so this is NOT a result to report; report runs on the rig, and use other farms or several seeds for the paper.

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
