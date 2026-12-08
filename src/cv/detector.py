"""Stage 1: Full-360-degree YOLO11n-obb odometer window detector (PyTorch & ONNX backends)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PROJECT_ROOT
from src.cv.rectifier import order_obb_corners

# Keep Ultralytics settings inside the workspace to avoid AppData permission issues
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))


@dataclass(frozen=True)
class OBBDetection:
    """Oriented bounding box returned in original full-resolution image pixel coordinates."""

    corners: list[tuple[float, float]]  # 4 ordered vertices [TL, TR, BR, BL] in full-res pixels
    confidence: float
    used_center_zoom: bool = False


def extract_best_obb_from_result(
    result: Any,
    conf_threshold: float = 0.35,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    used_center_zoom: bool = False,
) -> OBBDetection | None:
    """Extract the highest-confidence OBB above threshold from a single Ultralytics Result."""
    obb = getattr(result, "obb", None)
    if obb is None or len(obb) == 0:
        return None

    confs = obb.conf.cpu().numpy() if hasattr(obb.conf, "cpu") else np.asarray(obb.conf)
    polys = (
        obb.xyxyxyxy.cpu().numpy()
        if hasattr(obb.xyxyxyxy, "cpu")
        else np.asarray(obb.xyxyxyxy)
    )
    if len(confs) == 0:
        return None

    best_idx = int(np.argmax(confs))
    best_conf = float(confs[best_idx])
    if best_conf < conf_threshold:
        return None

    pts = np.asarray(polys[best_idx], dtype=np.float32).reshape(4, 2)
    pts[:, 0] += float(offset_xy[0])
    pts[:, 1] += float(offset_xy[1])
    ordered = order_obb_corners(pts)
    corners = [(float(x), float(y)) for x, y in ordered]
    return OBBDetection(
        corners=corners,
        confidence=best_conf,
        used_center_zoom=used_center_zoom,
    )


class OdometerDetector:
    """Wrapper around Ultralytics YOLO11n-obb supporting both .pt (PyTorch) and .onnx (ONNX Runtime)."""

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 800,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str | int | None = None,
        enable_center_zoom_retry: bool = True,
        center_zoom_fraction: float = 0.60,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.enable_center_zoom_retry = enable_center_zoom_retry
        self.center_zoom_fraction = float(center_zoom_fraction)
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Detector weights not found: {self.model_path}")
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path), task="obb")
        return self._model

    def _predict_single(self, image_bgr: np.ndarray) -> Any:
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "imgsz": self.imgsz,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        results = model.predict(image_bgr, **kwargs)
        return results[0] if results else None

    def detect(self, image_bgr: np.ndarray) -> OBBDetection | None:
        """Detect the odometer OBB in full-resolution pixel coordinates.

        If Pass 1 finds no detection and `enable_center_zoom_retry` is enabled, Pass 2 crops
        the central region of the full-resolution image (helping on distant buried-box meters)
        and translates the detected polygon back into original image coordinates.
        """
        if image_bgr is None or image_bgr.size == 0:
            return None

        res = self._predict_single(image_bgr)
        det = extract_best_obb_from_result(res, conf_threshold=self.conf_threshold)
        if det is not None or not self.enable_center_zoom_retry:
            return det

        # Pass 2: center zoom retry for small/buried ground-box meters
        h, w = image_bgr.shape[:2]
        frac = min(0.95, max(0.30, self.center_zoom_fraction))
        crop_w, crop_h = int(w * frac), int(h * frac)
        x0 = (w - crop_w) // 2
        y0 = (h - crop_h) // 2
        center_crop = image_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
        if center_crop.size == 0:
            return None

        res_zoom = self._predict_single(center_crop)
        return extract_best_obb_from_result(
            res_zoom,
            conf_threshold=self.conf_threshold,
            offset_xy=(float(x0), float(y0)),
            used_center_zoom=True,
        )
