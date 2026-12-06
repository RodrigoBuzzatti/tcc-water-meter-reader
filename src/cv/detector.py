"""Stage 1: Full-360-degree YOLO11n-obb odometer window detector (PyTorch & ONNX backends)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OBBDetection:
    """Oriented bounding box returned in original full-resolution image pixel coordinates."""

    corners: list[tuple[float, float]]  # 4 vertices (x, y) in full-res image coordinates
    confidence: float


class OdometerDetector:
    """Wrapper around Ultralytics YOLO11n-obb / ONNX Runtime (implemented in Phase 2)."""

    def __init__(self, model_path: str, imgsz: int = 800, conf_threshold: float = 0.35) -> None:
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold

    def detect(self, image_bgr: Any) -> OBBDetection | None:
        raise NotImplementedError("OdometerDetector.detect will be implemented in Phase 2.")
