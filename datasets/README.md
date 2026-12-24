# datasets/

Image data is **not** committed (see `.gitignore`). Expected layout (ImageFolder style, class folder names must match the list named by `class_mapping` in `configs/experiment.yaml`). The current default is `datasets/field/`, made by `scripts/build_field_data.py`:

```
datasets/
  lab1/<class_name>/*.jpg          # labelled, private to Jetson 1
  lab2/<class_name>/*.jpg          # labelled, private to Jetson 2
  farm1/images/*.jpg               # UNLABELLED field images for Pi 1 (any sub-folders)
  farm1_labeled/<class_name>/*.jpg # optional: labels for SCORING only (never used by the algorithm)
  farm2/images/*.jpg
  farm2_labeled/<class_name>/*.jpg
```

Make a realistic non-IID split from one dataset (PlantVillage, PlantDoc, ...):

```bash
python scripts/split_dataset.py --src /path/to/PlantVillage --out datasets --lab-cover 0.7 --farm-cover 0.4 --per-class 200
python scripts/make_class_mapping.py datasets/lab1 datasets/lab2 datasets/farm1_labeled datasets/farm2_labeled   # only if names differ from the template
```

Better science: give the labs and farms **different domains** (e.g. PlantVillage lab images on the labs, PlantDoc field images on the farms). Domain shift between labs and farms is what FedSPARC is for.
Copy only the folder a device needs onto that device (a Jetson needs its own `labN`, a Pi needs its own `farmN`).
