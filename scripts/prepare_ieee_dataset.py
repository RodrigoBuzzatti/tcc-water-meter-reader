"""Prepare IEEE DataPort dataset: grouped split, Mask->OBB YOLO labels, rectified crops, and sanity grids."""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.cv.data_prep import (
    corners_to_yolo_obb_line,
    grouped_train_val_test_split,
    mask_to_obb_corners,
    parse_ieee_filename,
)
from src.cv.rectifier import compute_red_on_right_score, rectify_odometer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def link_or_copy(src: Path, dst: Path) -> None:
    """Create a hardlink on NTFS when possible (fast, zero extra disk), else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def obb_angle_degrees(corners: np.ndarray) -> float:
    """Angle in degrees [-180, 180] of the ordered long top edge (TL -> TR)."""
    dx = float(corners[1, 0] - corners[0, 0])
    dy = float(corners[1, 1] - corners[0, 1])
    return math.degrees(math.atan2(dy, dx))


def save_visual_grids(
    obb_samples: list[tuple[Path, np.ndarray, str]],
    crop_samples: list[tuple[np.ndarray, str]],
    out_dir: Path,
    seed: int = 42,
) -> None:
    """Save 4x4 visual verification grids for OBB overlays and rectified crops."""
    rng = random.Random(seed)

    # 1. OBB overlay grid
    chosen_obb = rng.sample(obb_samples, min(16, len(obb_samples)))
    tiles_obb: list[np.ndarray] = []
    for img_path, corners, label in chosen_obb:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        poly = corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [poly], isClosed=True, color=(0, 255, 0), thickness=max(2, img.shape[1] // 250))
        tile = cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (320, 28), (0, 0, 0), -1)
        cv2.putText(tile, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)
        tiles_obb.append(tile)

    if tiles_obb:
        while len(tiles_obb) < 16:
            tiles_obb.append(np.zeros((320, 320, 3), dtype=np.uint8))
        rows = [np.hstack(tiles_obb[i : i + 4]) for i in range(0, 16, 4)]
        cv2.imwrite(str(out_dir / "eda_obb_samples.jpg"), np.vstack(rows))

    # 2. Rectified crop grid (4 cols x 4 rows)
    chosen_crops = rng.sample(crop_samples, min(16, len(crop_samples)))
    tiles_crop: list[np.ndarray] = []
    for crop, label in chosen_crops:
        canvas = np.full((96, 320, 3), 24, dtype=np.uint8)
        resized = cv2.resize(crop, (300, 60), interpolation=cv2.INTER_AREA)
        canvas[30:90, 10:310] = resized
        cv2.putText(canvas, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        tiles_crop.append(canvas)

    if tiles_crop:
        while len(tiles_crop) < 16:
            tiles_crop.append(np.full((96, 320, 3), 24, dtype=np.uint8))
        rows_c = [np.hstack(tiles_crop[i : i + 4]) for i in range(0, 16, 4)]
        cv2.imwrite(str(out_dir / "eda_crop_samples.jpg"), np.vstack(rows_c))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare IEEE DataPort OBB and crop datasets.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/ieee_dataport")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop-height", type=int, default=64)
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    masks_dir = raw_dir / "masks"
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks folder not found at {masks_dir}")

    image_paths = sorted(raw_dir.glob("*.jpg"))
    samples = [parse_ieee_filename(p) for p in image_paths]
    splits = grouped_train_val_test_split(samples, train_ratio=0.70, val_ratio=0.15, seed=args.seed)

    # Verify zero meter_id leakage across splits
    split_ids = {k: {s.meter_id for s in v} for k, v in splits.items()}
    assert not (split_ids["train"] & split_ids["val"]), "Leakage between train and val!"
    assert not (split_ids["train"] & split_ids["test"]), "Leakage between train and test!"
    assert not (split_ids["val"] & split_ids["test"]), "Leakage between val and test!"

    obb_root = args.out_dir / "obb_dataset"
    crops_root = args.out_dir / "crops_dataset"

    manifest_rows: list[dict[str, object]] = []
    obb_preview_pool: list[tuple[Path, np.ndarray, str]] = []
    crop_preview_pool: list[tuple[np.ndarray, str]] = []
    skipped = 0

    for split_name, split_samples in splits.items():
        (obb_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (obb_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        (crops_root / "images" / split_name).mkdir(parents=True, exist_ok=True)

        for sample in split_samples:
            mask_path = masks_dir / sample.path.name
            if not mask_path.exists():
                skipped += 1
                continue

            img = cv2.imread(str(sample.path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                skipped += 1
                continue

            img_h, img_w = img.shape[:2]
            try:
                corners = mask_to_obb_corners(mask)
            except ValueError:
                skipped += 1
                continue

            # 1. Write YOLO-OBB image link & normalized label
            dst_img = obb_root / "images" / split_name / sample.path.name
            dst_lbl = obb_root / "labels" / split_name / f"{sample.path.stem}.txt"
            link_or_copy(sample.path, dst_img)
            dst_lbl.write_text(
                corners_to_yolo_obb_line(corners, img_w, img_h, class_id=0) + "\n",
                encoding="utf-8",
            )

            # 2. Extract RAW (pre-CLAHE) full-res rectified crop, auto-oriented red-on-right
            crop_raw, quality = rectify_odometer(
                img,
                corners,
                target_height=args.crop_height,
                pad_x=0.04,
                pad_y=0.08,
                use_clahe=False,
                auto_orient_red_right=True,
            )
            crop_path = crops_root / "images" / split_name / sample.path.name
            cv2.imwrite(str(crop_path), crop_raw, [cv2.IMWRITE_JPEG_QUALITY, 95])

            red_score = compute_red_on_right_score(crop_raw)
            angle_deg = obb_angle_degrees(corners)

            manifest_rows.append(
                {
                    "filename": sample.path.name,
                    "split": split_name,
                    "source": sample.source,
                    "meter_id": sample.meter_id,
                    "reading_digits": sample.reading_digits,
                    "integer_str": sample.integer_str,
                    "decimal_str": sample.decimal_str,
                    "integer_digits": sample.integer_digits,
                    "decimal_digits": sample.decimal_digits,
                    "img_w": img_w,
                    "img_h": img_h,
                    "crop_w": crop_raw.shape[1],
                    "crop_h": crop_raw.shape[0],
                    "obb_angle_deg": round(angle_deg, 2),
                    "laplacian_var": round(quality.laplacian_variance, 2),
                    "glare_ratio": round(quality.glare_white_ratio, 4),
                    "red_on_right_score": round(red_score, 4),
                }
            )

            if split_name == "val" and len(obb_preview_pool) < 64:
                obb_preview_pool.append((sample.path, corners, f"{sample.integer_str}.{sample.decimal_str}"))
                crop_preview_pool.append((crop_raw, f"{sample.integer_str}.{sample.decimal_str} ({angle_deg:.0f}deg)"))

    # 3. Write Ultralytics YOLO-OBB dataset.yaml
    dataset_yaml = {
        "path": str(obb_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "odometer"},
    }
    with (obb_root / "dataset.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dataset_yaml, handle, sort_keys=False)

    # 4. Write crops manifest.csv
    manifest_path = crops_root / "manifest.csv"
    if manifest_rows:
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    # 5. Save visual sanity grids
    save_visual_grids(obb_preview_pool, crop_preview_pool, args.out_dir, seed=args.seed)

    counts = {k: sum(1 for r in manifest_rows if r["split"] == k) for k in ("train", "val", "test")}
    print("=" * 60)
    print("IEEE DataPort preparation complete!")
    print(f"  Processed: {len(manifest_rows)} | Skipped: {skipped}")
    print(f"  Splits (zero meter-ID leakage): train={counts['train']}, val={counts['val']}, test={counts['test']}")
    print(f"  OBB dataset YAML:  {obb_root / 'dataset.yaml'}")
    print(f"  Crops manifest:    {manifest_path}")
    print(f"  Visual grids:      {args.out_dir / 'eda_obb_samples.jpg'} & eda_crop_samples.jpg")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
