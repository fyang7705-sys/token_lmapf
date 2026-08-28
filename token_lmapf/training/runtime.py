"""Shared runtime helpers for current training stages."""
import os
import random
import shutil
import subprocess
import numpy as np
import torch

def cuda_driver_available() -> bool:
    if torch.version.cuda is None:
        return False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in {"", "-1"}:
        return False
    executable = shutil.which("nvidia-smi")
    return executable is not None and subprocess.run([executable, "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0

def seed_everything(seed: int, *, initialize_cuda: bool = True) -> None:
    random.seed(seed); np.random.seed(seed)
    if initialize_cuda:
        torch.manual_seed(seed)
        if cuda_driver_available(): torch.backends.cudnn.benchmark = True
    else: torch.random.default_generator.manual_seed(seed)
    torch.use_deterministic_algorithms(False)

def resolve_device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and cuda_driver_available() else name)
