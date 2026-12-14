"""Build a fresh DIVA training directory from a pinned OpenVLA-OFT checkout."""
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
PIN = "e4287e94541f459edc4feabc4e181f537cd569a8"
DEST = ROOT / "oft"
FILES = [
    "experiments/robot/libero/libero_utils.py",
    "experiments/robot/libero/run_libero_eval.py",
    "experiments/robot/openvla_utils.py",
    "experiments/robot/robot_utils.py",
    "prismatic/extern/hf/configuration_prismatic.py",
    "diva_core.py",
    "prismatic/extern/hf/modeling_prismatic.py",
    "prismatic/util/data_utils.py",
    "prismatic/vla/datasets/datasets.py",
    "vla-scripts/finetune.py"
]


def main():
    if DEST.exists():
        raise SystemExit("oft/ already exists. Use a fresh directory to avoid overwriting local work.")
    subprocess.run(["git", "clone", "--no-checkout", "https://github.com/moojink/openvla-oft.git", str(DEST)], check=True)
    subprocess.run(["git", "checkout", "--detach", PIN], cwd=DEST, check=True)
    for name in FILES:
        shutil.copyfile(ROOT / name, DEST / name)
    print("DIVA training tree ready in", DEST)


if __name__ == "__main__":
    main()
