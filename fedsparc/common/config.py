import json, os, yaml

def load_yaml(path):
    with open(path) as f: return yaml.safe_load(f)

def load_class_names(path):
    """class_mapping.json: {"classes": [name, ...]} (index = class id) - must be IDENTICAL on every device."""
    with open(path) as f: d = json.load(f)
    return d["classes"] if isinstance(d, dict) else d

def server_url(ex, override=None):
    """--server flag, else FEDSPARC_SERVER, else experiment.yaml."""
    url = override or os.environ.get("FEDSPARC_SERVER") or ex["server"]["url"]
    if "MAC_IP" in url: raise SystemExit("Set the Mac's address first: edit server.url in configs/experiment.yaml, or export FEDSPARC_SERVER=http://<mac-ip>:8000")
    return url

def server_key(ex): return os.environ.get("FEDSPARC_KEY") or ex["server"]["key"]

def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
