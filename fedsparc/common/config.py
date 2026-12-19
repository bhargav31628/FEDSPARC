import json, os, yaml

def load_yaml(path):
    with open(path) as f: return yaml.safe_load(f)

def load_class_names(path):
    """class_mapping.json: {"classes": [name, ...]} (index = class id) - must be IDENTICAL on every device."""
    with open(path) as f: d = json.load(f)
    return d["classes"] if isinstance(d, dict) else d

def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
