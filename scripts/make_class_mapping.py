"""Build configs/class_mapping.json as the UNION of class folder names over all dataset roots (same list must be used on every device).
  python scripts/make_class_mapping.py datasets/lab1 datasets/lab2 datasets/farm1 datasets/farm2"""
import json, os, sys
names = sorted({d for root in sys.argv[1:] for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))})
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "class_mapping.json"); json.dump({"classes": names}, open(out, "w"), indent=1); print(len(names), "classes ->", out)
