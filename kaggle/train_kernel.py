"""Kaggle entry point: runs the uploaded src/train.py on the attached HAM10000 dataset.

Kaggle mounts datasets read-only under /kaggle/input and keeps whatever lands in
/kaggle/working as the run's output. Nothing else persists.
"""
import subprocess
import sys
from pathlib import Path

KAGGLE_INPUT_DIR = Path("/kaggle/input")
KAGGLE_OUTPUT_DIR = Path("/kaggle/working")

_ = subprocess.run(["nvidia-smi"], check=False)

# Kaggle's preinstalled torch dropped sm_60 (the P100) in torch 2.5. 2.4.1 still supports it.
# Same fix as FoolsGoldDetector/kaggle/train_kernel.py.
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "torch==2.4.1", "torchvision==0.19.1",
    "--index-url", "https://download.pytorch.org/whl/cu118",
], check=True)

import torch  # noqa: E402  (imported after the reinstall on purpose)

if not torch.cuda.is_available():
    raise SystemExit("No GPU attached. Turn on the GPU accelerator for this kernel.")
print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}", flush=True)

train_script_path = next(KAGGLE_INPUT_DIR.rglob("src/train.py"))
train_command = [
    sys.executable, str(train_script_path),
    "--data-dir", str(KAGGLE_INPUT_DIR),
    "--out-dir", str(KAGGLE_OUTPUT_DIR),
]
print("running: " + " ".join(train_command), flush=True)
raise SystemExit(subprocess.run(train_command, check=False).returncode)
