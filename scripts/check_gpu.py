"""Verify local Python 3.11+, PyTorch CUDA (GTX 1650), core CV libraries, and dataset folders."""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

REQUIRED_MODULES = [
    "torch",
    "torchvision",
    "ultralytics",
    "cv2",
    "albumentations",
    "onnxruntime",
    "fastapi",
    "sqlalchemy",
    "yaml",
]


def main() -> int:
    print("=" * 60)
    print("TCC Water Meter Reader — Environment & GPU Check")
    print("=" * 60)
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")

    missing: list[str] = []
    for mod in REQUIRED_MODULES:
        try:
            loaded = importlib.import_module(mod)
            version = getattr(loaded, "__version__", "installed")
            print(f"  [OK] {mod:<15} {version}")
        except ImportError:
            print(f"  [MISSING] {mod}")
            missing.append(mod)

    print("-" * 60)
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"PyTorch CUDA available: {cuda_ok}")
        if cuda_ok:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024**3)
            print(f"  GPU Device:   {props.name}")
            print(f"  VRAM Total:   {vram_gb:.2f} GB")
            print(f"  CUDA Version: {torch.version.cuda}")
            # Quick smoke tensor op on GPU
            x = torch.randn((256, 256), device="cuda")
            _ = (x @ x).sum().item()
            print("  [OK] GPU smoke matmul succeeded.")
        else:
            print(
                "  [WARN] CUDA not detected. Reinstall PyTorch with CUDA 12.4:\n"
                "         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124"
            )
    except ImportError:
        pass

    print("-" * 60)
    for rel in ["data/raw/ieee_dataport", "data/raw/condo"]:
        folder = PROJECT_ROOT / rel
        if folder.exists():
            files = [p for p in folder.rglob("*") if p.is_file() and p.name != ".gitkeep"]
            print(f"Dataset folder '{rel}': {len(files)} file(s) found")
        else:
            print(f"Dataset folder '{rel}': NOT FOUND")

    print("=" * 60)
    if missing:
        print(f"Missing packages ({len(missing)}): {', '.join(missing)}")
        return 1
    print("Environment check passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
