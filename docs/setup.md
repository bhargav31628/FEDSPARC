# Setup and run order

| device | role | trains | command |
|---|---|---|---|
| MacBook | federated server | nothing, it averages | `run_server.sh`, `start_federated.py` |
| Jetson 1 (`lab1`) | lab | ResNet-18 teacher → MobileNetV2 + MobileNetV3-Small | `train_lab1.py` |
| Jetson 2 (`lab2`) | lab | ResNet-50 teacher → MobileNetV2 + MobileNetV3-Small | `train_lab2.py` |
| Pi 1 (`farm1`) | farm | nothing, runs the global V3-Small | `raspberry_farm fetch`, `run` |
| Pi 2 (`farm2`) | farm | nothing, runs the global V2 | `raspberry_farm fetch`, `run` |

## 1. MacBook
Terminal 1 (leave it open; the first start installs torch):
```bash
./scripts/run_server.sh            # prints http://<mac-ip>:8000
```
Terminal 2:
```bash
source .venv/bin/activate
python scripts/start_federated.py
python scripts/start_federated.py --status      # any time: how far is it?
```
Firewall: allow Python (System Settings > Network > Firewall). All devices need the same Wi-Fi.

## 2. Every Jetson and Pi, once
Copy this repo and that device's photos. The files in `configs/` must be the same everywhere.
```bash
pip install numpy scipy pyyaml requests Pillow     # plus torch + torchvision: on a Jetson use NVIDIA's JetPack wheels
export FEDSPARC_SERVER=http://<mac-ip>:8000        # or write it into configs/experiment.yaml
python scripts/check_connection.py --server $FEDSPARC_SERVER
```

## 3. Jetsons, both at the same time
```bash
python scripts/train_lab1.py --pretrained          # on Jetson 1
python scripts/train_lab2.py --pretrained          # on Jetson 2
```
Each one trains its teacher, joins the federated rounds, then sends its class packet. They wait for each other through the Mac.
If a Jetson stops, run the same command with `--skip-teacher` instead of `--pretrained`: it continues from the current round.

Default data: `python scripts/build_field_data.py` on the Mac (Tanzania for lab 1, Ghana for lab 2, unseen mixtures for the farms). Suggested first run: `start_federated.py --rounds 8`, then `--epochs 4` on both labs. For the older PlantVillage/PlantDoc data set `class_mapping: configs/class_mapping.json` and the `datasets/twolab/...` paths again.

## 4. Pis, after both Jetsons print "all done"
```bash
python -m fedsparc.devices.raspberry_farm fetch --farm farm1       # farm2 on Pi 2
python -m fedsparc.devices.raspberry_farm run --farm farm1 --labels datasets/field/farm1_labeled
```

## Where results land
`results/labN_federated_<run>.csv` (every round) · `results/farmN_report.json` (class shares, kept classes, accuracy) · `checkpoints/global_<arch>.pt`

## Troubleshooting
| symptom | cause / fix |
|---|---|
| `check_connection` fails | same network? Mac firewall? Mac IP changed (ipconfig getifaddr en0)? server still running? |
| HTTP 409 on packet/model | device uses different anchors/classes: same `class_mapping.json`, `embedding_dim`, `anchor_seed` everywhere |
| "The Mac refused: ..." | the message says what did not match; usually `configs/` differs between devices |
| a Jetson says "waiting for lab2" | normal: a round closes only when both labs have uploaded |
| "run ... is still going" | an earlier run is unfinished: `start_federated.py --restart` |
| `AdaBN needs BatchNorm` | architecture has no BN (e.g. LayerNorm model): use a ResNet/MobileNet/GhostNet |
| CUDA out of memory (Jetson) | lower `--bs`, use `--pretrained` + fewer epochs, or train in Colab |
