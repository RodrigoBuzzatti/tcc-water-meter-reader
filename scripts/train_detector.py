"""Train Stage 1 YOLO11n-obb odometer detector on GTX 1650 (4 GB) and export ONNX weights."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from src.config import PROJECT_ROOT, load_yaml_config

# Keep Ultralytics settings inside the workspace
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))


def main() -> int:
    cfg = load_yaml_config("detector_obb.yaml")

    parser = argparse.ArgumentParser(description="Train YOLO11n-obb odometer detector.")
    parser.add_argument("--weights", type=str, default=str(cfg.get("model", "yolo11n-obb.pt")))
    parser.add_argument("--data", type=str, default=str(cfg.get("data", "data/processed/obb_dataset/dataset.yaml")))
    parser.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 100)))
    parser.add_argument("--batch", type=int, default=int(cfg.get("batch", 6)))
    parser.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 800)))
    parser.add_argument("--workers", type=int, default=int(cfg.get("workers", 2)))
    parser.add_argument("--patience", type=int, default=int(cfg.get("patience", 20)))
    parser.add_argument("--device", type=str, default=str(cfg.get("device", "0")))
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP (FP32 fallback for GTX 1650 NaNs)")
    parser.add_argument("--name", type=str, default=str(cfg.get("name", "yolo11n_obb_meter")))
    parser.add_argument("--skip-export", action="store_true", help="Skip ONNX export after training")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        print("[WARN] CUDA not available; falling back to CPU.")
        device = "cpu"

    use_amp = False if args.no_amp else bool(cfg.get("amp", True))
    if device == "cpu":
        use_amp = False

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    print("=" * 64)
    print("Stage 1 Training — YOLO11n-obb Odometer Detector")
    print("=" * 64)
    print(f"  Weights:   {args.weights}")
    print(f"  Dataset:   {data_path}")
    print(f"  Device:    {device} | AMP: {use_amp}")
    print(f"  Epochs:    {args.epochs} (patience={args.patience}) | imgsz={args.imgsz} | batch={args.batch}")
    print(f"  Augs:      degrees={cfg.get('degrees', 180.0)}, scale={cfg.get('scale', 0.65)}, mosaic={cfg.get('mosaic', 1.0)}")
    print("=" * 64)

    model = YOLO(args.weights)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        amp=use_amp,
        cache=cfg.get("cache", False),
        degrees=float(cfg.get("degrees", 180.0)),
        scale=float(cfg.get("scale", 0.65)),
        translate=float(cfg.get("translate", 0.15)),
        mosaic=float(cfg.get("mosaic", 1.0)),
        hsv_h=float(cfg.get("hsv_h", 0.02)),
        hsv_s=float(cfg.get("hsv_s", 0.5)),
        hsv_v=float(cfg.get("hsv_v", 0.4)),
        fliplr=float(cfg.get("fliplr", 0.0)),
        flipud=float(cfg.get("flipud", 0.0)),
        project=str(PROJECT_ROOT / cfg.get("project", "runs/obb")),
        name=args.name,
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights not found at {best_pt}")

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dst_pt = models_dir / "detector_obb.pt"
    shutil.copy2(best_pt, dst_pt)
    print(f"\n[OK] Copied best PyTorch weights to: {dst_pt}")

    # Evaluate on held-out test split
    best_model = YOLO(str(dst_pt))
    test_metrics = best_model.val(data=str(data_path), split="test", imgsz=args.imgsz, device=device)
    print(
        f"[TEST METRICS] mAP@50 = {test_metrics.box.map50:.4f} | "
        f"mAP@50-95 = {test_metrics.box.map:.4f} | "
        f"Precision = {test_metrics.box.mp:.4f} | Recall = {test_metrics.box.mr:.4f}"
    )

    if not args.skip_export:
        onnx_exported = Path(best_model.export(format="onnx", imgsz=args.imgsz, simplify=False))
        dst_onnx = models_dir / "detector_obb.onnx"
        if onnx_exported.resolve() != dst_onnx.resolve():
            shutil.copy2(onnx_exported, dst_onnx)
        print(f"[OK] Exported ONNX model to: {dst_onnx} ({dst_onnx.stat().st_size / (1024 * 1024):.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
