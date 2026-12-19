"""Hardware-day check: what can this device run?  python scripts/benchmark_device.py --arch resnet50 --device auto
Prints device, memory, inference latency and (on GPU) peak memory for batch 1 and 16, plus a 2-step training memory test."""
import argparse, os, sys, time, platform, torch; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedsparc.common.models import EmbedNet, count_params
from fedsparc.common.data import pick_device
ap = argparse.ArgumentParser(); ap.add_argument("--arch", default="mobilenet_v2"); ap.add_argument("--d", type=int, default=256); ap.add_argument("--device", default="auto"); ap.add_argument("--train", action="store_true"); a = ap.parse_args()
dev = pick_device(a.device); m = EmbedNet(a.arch, a.d).to(dev).eval(); print(f"{platform.machine()} | torch {torch.__version__} | device {dev} | {a.arch}: {count_params(m)/1e6:.1f} M params, {count_params(m)*4/1e6:.0f} MB fp32")
for bs in (1, 16):
    x = torch.randn(bs, 3, 224, 224, device=dev)
    with torch.no_grad():
        m(x); t = time.time(); [m(x) for _ in range(5)]; (torch.cuda.synchronize() if dev == "cuda" else None); dt = (time.time() - t) / 5
    print(f"  inference batch {bs}: {1000*dt:.0f} ms/batch ({1000*dt/bs:.0f} ms/image)" + (f", peak GPU mem {torch.cuda.max_memory_allocated()/1e6:.0f} MB" if dev == "cuda" else ""))
if a.train:
    m.train(); opt = torch.optim.SGD(m.parameters(), lr=1e-3); x = torch.randn(8, 3, 224, 224, device=dev)
    try:
        for _ in range(2): opt.zero_grad(); m(x).sum().backward(); opt.step()
        print("  training batch 8: OK" + (f", peak GPU mem {torch.cuda.max_memory_allocated()/1e6:.0f} MB" if dev == "cuda" else ""))
    except RuntimeError as e: print("  training batch 8 FAILED (out of memory?) ->", str(e)[:80], "- train this model on Colab instead")
