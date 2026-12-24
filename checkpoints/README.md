# checkpoints/
Model files (`*.pt`) are git-ignored.
- `labN_teacher.pt`   teacher (e.g. ResNet-50) trained with the anchor loss: `scripts/train_lab1.py`
- `labN_student_<arch>.pt`   distilled student: `scripts/distill_student.py`
- `global_<arch>.pt`   final federated student, saved on each lab by `scripts/train_labN.py`
- `farmN_<arch>.pt`   global student downloaded by a farm: `python -m fedsparc.devices.raspberry_farm fetch --farm farm1`
Every checkpoint carries `arch`, `d`, `anchor_hash`, `class_hash`, `n`. The server and `fedavg` refuse to mix checkpoints whose hashes differ.
