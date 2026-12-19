#!/usr/bin/env bash
# Start the FedSPARC server (MacBook).  FEDSPARC_KEY=secret ./scripts/run_server.sh
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate && pip install -q numpy scipy pyyaml requests fastapi uvicorn
export FEDSPARC_KEY="${FEDSPARC_KEY:-change-me}"
echo "Server on: http://$(ipconfig getifaddr en0 2>/dev/null || hostname -I | cut -d' ' -f1):8000   (key: $FEDSPARC_KEY)"
exec caffeinate -i uvicorn fedsparc.devices.server:app --host 0.0.0.0 --port 8000 2>/dev/null || exec uvicorn fedsparc.devices.server:app --host 0.0.0.0 --port 8000
