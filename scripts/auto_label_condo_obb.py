"""Auto-detect OBB polygons on real condominium photos, generate verification previews, and optionally review interactively."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.config import PROJECT_ROOT
from src.cv.data_prep import corners_to_yolo_obb_line, parse_condo_filename
from src.cv.detector import OdometerDetector
from src.cv.rectifier import apply_lab_clahe, order_obb_corners, rectify_odometer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def interactive_redraw_obb(image_bgr: np.ndarray, window_title: str) -> np.ndarray | None:
    """Open an OpenCV window letting the user click 4 corners around the odometer."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 1100.0 / max(h, w))
    display_base = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
    clicked: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((x, y))

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_title, on_mouse)

    while True:
        canvas = display_base.copy()
        for pt in clicked:
            cv2.circle(canvas, pt, 5, (0, 255, 0), -1)
        if len(clicked) >= 2:
            cv2.polylines(canvas, [np.array(clicked, dtype=np.int32)], False, (0, 255, 0), 2)
        if len(clicked) == 4:
            cv2.polylines(canvas, [np.array(clicked, dtype=np.int32)], True, (0, 255, 255), 2)
        cv2.putText(
            canvas,
            f"Click 4 corners ({len(clicked)}/4) | Enter=Save | C=Clear | Esc=Skip",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window_title, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10) and len(clicked) == 4:
            cv2.destroyWindow(window_title)
            pts = np.array([(x / scale, y / scale) for x, y in clicked], dtype=np.float32)
            return order_obb_corners(pts)
        if key in (ord("c"), ord("C")):
            clicked.clear()
        if key == 27:
            cv2.destroyWindow(window_title)
            return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label condominium photos with trained YOLO11n-obb.")
    parser.add_argument("--condo-dir", type=Path, default=PROJECT_ROOT / "data/raw/condo")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models/detector_obb.pt")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/processed/condo_obb")
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--interactive", action="store_true", help="Open OpenCV reviewer to verify/redraw boxes")
    args = parser.parse_args()

    detector = OdometerDetector(
        model_path=args.weights,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        enable_center_zoom_retry=True,
    )

    labels_dir = args.out_dir / "labels"
    crops_dir = args.out_dir / "crops"
    labels_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in args.condo_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        print(f"No images found in {args.condo_dir}")
        return 1

    preview_rows: list[np.ndarray] = []
    detected_count = 0

    for img_path in images:
        try:
            parsed = parse_condo_filename(img_path)
            gt_text = f"{parsed.meter_id} | GT: {parsed.integer_str}.{parsed.decimal_str}"
        except ValueError:
            gt_text = img_path.name

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Could not read {img_path.name}")
            continue

        img_h, img_w = img.shape[:2]
        det = detector.detect(img)
        corners = np.asarray(det.corners, dtype=np.float32) if det is not None else None
        conf = det.confidence if det is not None else 0.0
        zoom_tag = " [zoom]" if (det and det.used_center_zoom) else ""

        if args.interactive:
            vis = img.copy()
            if corners is not None:
                cv2.polylines(vis, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 4)
            scale = min(1.0, 1000.0 / max(img_h, img_w))
            disp = cv2.resize(vis, (int(img_w * scale), int(img_h * scale)))
            cv2.putText(
                disp,
                f"{gt_text} | conf={conf:.2f}{zoom_tag} | Enter=OK R=Redraw S=Skip",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 180),
                2,
            )
            cv2.imshow("Review OBB", disp)
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyWindow("Review OBB")
            if key in (ord("r"), ord("R")):
                corners = interactive_redraw_obb(img, f"Redraw: {img_path.name}")
                conf = 1.0 if corners is not None else 0.0
            elif key in (ord("s"), ord("S")):
                corners = None

        # Build visual row: [Overlay (360x240)] | [Raw Crop (300x120) / CLAHE Crop (300x120)]
        overlay = img.copy()
        crop_panel = np.full((240, 320, 3), 24, dtype=np.uint8)

        if corners is not None:
            detected_count += 1
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            lbl_path.write_text(
                corners_to_yolo_obb_line(corners, img_w, img_h, class_id=0) + "\n",
                encoding="utf-8",
            )
            cv2.polylines(
                overlay,
                [corners.astype(np.int32).reshape(-1, 1, 2)],
                True,
                (0, 255, 0),
                max(3, img_w // 220),
            )
            crop_raw, quality = rectify_odometer(
                img, corners, target_height=64, use_clahe=False, auto_orient_red_right=True
            )
            crop_clahe = apply_lab_clahe(crop_raw)
            cv2.imwrite(str(crops_dir / f"{img_path.stem}_raw.jpg"), crop_raw)
            cv2.imwrite(str(crops_dir / f"{img_path.stem}_clahe.jpg"), crop_clahe)

            r_vis = cv2.resize(crop_raw, (300, 76), interpolation=cv2.INTER_AREA)
            c_vis = cv2.resize(crop_clahe, (300, 76), interpolation=cv2.INTER_AREA)
            crop_panel[30:106, 10:310] = r_vis
            crop_panel[146:222, 10:310] = c_vis
            cv2.putText(
                crop_panel,
                f"Raw | blur={quality.laplacian_variance:.0f} glare={quality.glare_white_ratio:.2f}",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
            )
            cv2.putText(
                crop_panel,
                "LAB-CLAHE Enhanced",
                (10, 136),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (120, 230, 255),
                1,
            )
            print(f"  [OK]   {img_path.name:<28} conf={conf:.3f}{zoom_tag} | {gt_text}")
        else:
            cv2.putText(
                crop_panel,
                "NO DETECTION",
                (70, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (60, 80, 255),
                2,
            )
            print(f"  [MISS] {img_path.name:<28} no OBB detected | {gt_text}")

        left_tile = cv2.resize(overlay, (360, 240), interpolation=cv2.INTER_AREA)
        cv2.rectangle(left_tile, (0, 0), (360, 28), (0, 0, 0), -1)
        cv2.putText(
            left_tile,
            f"{gt_text} ({conf:.2f}{zoom_tag})",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 180) if corners is not None else (80, 80, 255),
            1,
        )
        preview_rows.append(np.hstack([left_tile, crop_panel]))

    if preview_rows:
        preview_path = args.out_dir / "condo_obb_preview.jpg"
        cv2.imwrite(str(preview_path), np.vstack(preview_rows))
        print(f"\nSaved condo OBB preview to: {preview_path}")

    print(f"Summary: detected {detected_count}/{len(images)} condominium photos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
