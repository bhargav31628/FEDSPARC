#!/usr/bin/env bash
# Start the FedSPARC server (MacBook).  FEDSPARC_KEY=secret ./scripts/run_server.sh
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
# torch does the averaging; torchvision builds the round-0 students
python -m pip install -q numpy scipy pyyaml requests fastapi uvicorn certifi Pillow torch torchvision
export FEDSPARC_KEY="${FEDSPARC_KEY:-change-me}"
IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | cut -d' ' -f1 || true)
echo "Server on: http://${IP:-<mac-ip>}:8000   (put this address in configs/experiment.yaml on every device)"
RUN="python -m uvicorn fedsparc.devices.server:app --host 0.0.0.0 --port 8000 --no-access-log"
if command -v caffeinate >/dev/null; then exec caffeinate -i $RUN; else exec $RUN; fi
