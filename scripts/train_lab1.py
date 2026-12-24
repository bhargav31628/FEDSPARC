"""Everything Jetson 1 does: train the ResNet-18 teacher, train MobileNetV2 and MobileNetV3-Small in federated rounds with the Mac, send the class packet.
  python scripts/train_lab1.py --pretrained                  # full job (photos: datasets/field/lab1, see configs/devices.yaml)
  python scripts/train_lab1.py --skip-teacher                # teacher is already trained: continue with the federated rounds
Start the Mac first (scripts/run_server.sh, then scripts/start_federated.py). Out of memory? Add --bs 16."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.devices.jetson_lab import main
if __name__ == "__main__": main(["all", "--lab", "lab1"] + sys.argv[1:])
