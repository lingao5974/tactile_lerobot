#!/usr/bin/env python3
"""Check whether the active environment can run this tactile LeRobot project."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import shutil
import subprocess
import sys
from pathlib import Path


REQUIRED_PACKAGES = [
    "lerobot",
    "torch",
    "torchvision",
    "torchcodec",
    "pyarrow",
    "pandas",
    "numpy",
]


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "MISSING"


def check_import(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception as exc:
        print(f"IMPORT_FAILED {name}: {exc}")
        return False


def check_ffmpeg() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg: MISSING")
        return False

    result = subprocess.run(
        [ffmpeg, "-version"],
        check=False,
        capture_output=True,
        text=True,
    )
    first_line = (result.stdout or result.stderr).splitlines()[0]
    print(f"ffmpeg: {first_line}")
    return result.returncode == 0


def check_project_converter() -> bool:
    converter = Path("scripts/convert_to_lerobot.py")
    sampler = Path("scripts/sample_lerobot_dataset.py")
    ok = converter.exists() and sampler.exists()
    print(f"project_scripts: {'OK' if ok else 'MISSING'}")
    return ok


def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    ok = True

    for package in REQUIRED_PACKAGES:
        version = package_version(package)
        print(f"{package}: {version}")
        ok = ok and version != "MISSING" and check_import(package)

    try:
        import torch

        print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"torch.cuda.device: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch_cuda_check_failed: {exc}")
        ok = False

    ok = check_ffmpeg() and ok
    ok = check_project_converter() and ok

    if ok:
        print("OK")
        return

    print("FAILED")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
