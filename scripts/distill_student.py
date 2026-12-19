"""Stage 1: distill the lab's teacher into a student for the farms.  python scripts/distill_student.py --lab lab1 --arch mobilenet_v2 --data datasets/lab1 --upload"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.devices.jetson_lab import main
main(["distill"] + sys.argv[1:])
