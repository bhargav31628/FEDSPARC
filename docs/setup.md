# Setup (hardware day)

## 0. Roles
| device | role | runs |
|---|---|---|
| MacBook | server | `scripts/run_server.sh` |
| Jetson 1, Jetson 2 | labs (ResNet-50 teachers) | `train_lab*.py`, `jetson_lab embed/packet/distill` |
| Raspberry Pi 1, Pi 2 | farms (MobileNet students) | `raspberry_farm fetch/run` |

## 1. Server (MacBook)
```bash
cd FedSPARC && FEDSPARC_KEY=pick-a-secret ./scripts/run_server.sh      # prints http://IP:8000
# firewall: System Settings > Network > Firewall off (or allow Python); same router/hotspot as the devices
curl -H "X-Key: pick-a-secret" http://IP:8000/status
```
Pin the shared geometry once (after `configs/class_mapping.json` is final):
```bash
python - <<'PY'
import requests, json
from fedsparc.common.anchors import etf_anchors, anchor_hash, class_hash
names = json.load(open("configs/class_mapping.json"))["classes"]; A = etf_anchors(len(names), 256, 0)
print(requests.post("http://IP:8000/config", headers={"X-Key": "pick-a-secret"}, json=dict(C=len(names), d=256, anchor_hash=anchor_hash(A), class_hash=class_hash(names))).json())
PY
```

## 2. Every device
```bash
git clone <repo> FedSPARC   # or copy the folder (scp -r / USB)
cd FedSPARC && python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy pyyaml requests Pillow            # always
pip install torch torchvision                              # Pi: pip wheels (aarch64); Jetson: NVIDIA JetPack torch wheel (see NVIDIA forum / docs)
# edit configs/experiment.yaml: server.url and server.key
python scripts/check_connection.py --server http://IP:8000 --key pick-a-secret
python scripts/benchmark_device.py --arch resnet50 --device auto --train     # Jetson: can it train ResNet-50? how fast?
python scripts/benchmark_device.py --arch mobilenet_v2                       # Pi: inference speed
```
**Jetson tip:** if ResNet-50 training does not fit in memory, train the teachers in Colab (`notebooks/stage1_colab_starter.ipynb`), copy `labN_teacher.pt` to `checkpoints/`, and run only embedding/packet/distillation on the Jetson.
Install `timm` only if you want GhostNet.

## 3. Run order (see docs/experiments.md for the full protocol)
1. `python scripts/split_dataset.py ...` then copy `datasets/labN` / `datasets/farmN` to the right devices.
2. Jetsons: `python scripts/train_lab1.py --data datasets/lab1 --pretrained --epochs 10` (lab2 likewise).
3. Jetsons: `python -m fedsparc.devices.jetson_lab distill --lab lab1 --arch mobilenet_v2 --upload` (identical `student_init_seed` on both).
4. Mac: `python scripts/aggregate_students.py --server http://IP:8000 --arch mobilenet_v2`
5. Jetsons: `jetson_lab embed --lab lab1` then `jetson_lab packet --lab lab1` (packets go to the server).
6. Pis: `raspberry_farm fetch --farm farm1` then `raspberry_farm run --farm farm1 --images datasets/farm1/images --labels datasets/farm1_labeled --audit`.

## Troubleshooting
| symptom | cause / fix |
|---|---|
| `check_connection` fails | same network? Mac firewall? Mac IP changed (ipconfig getifaddr en0)? server still running? |
| HTTP 409 on packet/model | device uses different anchors/classes: same `class_mapping.json`, `embedding_dim`, `anchor_seed` everywhere |
| FedAvg `AggregationError` | different arch / d / hashes, or students not trained from the same init |
| `AdaBN needs BatchNorm` | architecture has no BN (e.g. LayerNorm model): use a ResNet/MobileNet/GhostNet |
| CUDA out of memory (Jetson) | lower `--bs`, use `--pretrained` + fewer epochs, or train in Colab |
