"""Stage 1 on Jetson 1: train the ResNet-50 teacher with the anchor loss.  python scripts/train_lab1.py --data datasets/lab1 --epochs 10 [--pretrained]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.devices.jetson_lab import main
main(["teacher", "--lab", "lab1"] + sys.argv[1:])
