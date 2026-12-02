"""Read-only environment report; no restricted files touched."""
from __future__ import annotations

import importlib.util
import json
import platform
import subprocess
import sys


def main() -> None:
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "modules": {n: bool(importlib.util.find_spec(n)) for n in ["ep_apt", "numpy", "pandas", "sklearn", "PIL", "torch", "torchvision", "timm", "pytest"]},
    }
    try:
        report["git_version"] = subprocess.check_output(["git", "--version"], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        report["git_version"] = "unavailable"
    if report["modules"]["torch"]:
        import torch
        report["torch"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
