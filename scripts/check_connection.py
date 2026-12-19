"""Run on every Pi / Jetson first:  python scripts/check_connection.py --server http://MAC_IP:8000 --key pick-a-secret"""
import argparse, requests, time
ap = argparse.ArgumentParser(); ap.add_argument("--server", required=True); ap.add_argument("--key", default="change-me"); a = ap.parse_args(); t = time.time()
try:
    r = requests.get(a.server.rstrip("/") + "/status", headers={"X-Key": a.key}, timeout=10); r.raise_for_status(); j = r.json()
    print(f"OK in {1000*(time.time()-t):.0f} ms | active labs {j['active_labs']} | mode {j['mode_now']} | nodes {len(j['nodes'])}")
except Exception as e: print("FAILED:", e, "\n -> same Wi-Fi/router? Mac firewall off or Python allowed? correct IP (ipconfig getifaddr en0)? server still running?")
