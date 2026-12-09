"""End-to-end Computer Vision pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.cv.detector import OBBDetection, OdometerDetector
from src.cv.recognizer import DigitRecognizer, RecognitionResult
from src.cv.rectifier import QualityMetrics, rectify_odometer
from src.cv.splitter import SplitReading, split_reading


@dataclass(frozen=True)
class PipelineOutput:
    detected: bool
    detection: OBBDetection | None = None
    quality: QualityMetrics | None = None
    recognition: RecognitionResult | None = None
    split: SplitReading | None = None
    crop_bgr: np.ndarray | None = None


class MeterReaderPipeline:
    """Orchestrates Stage 1 (OBB) -> Stage 2 (Warp/CLAHE) -> Stage 3 (STR) -> Stage 4 (Split)."""

    def __init__(
        self,
        detector: OdometerDetector,
        recognizer: DigitRecognizer,
        use_clahe: bool = True,
        min_laplacian_variance: float = 35.0,
        max_glare_white_ratio: float = 0.35,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.use_clahe = use_clahe
        self.min_laplacian_variance = min_laplacian_variance
        self.max_glare_white_ratio = max_glare_white_ratio

    def predict(
        self,
        image_bgr: np.ndarray,
        integer_digits: int = 4,
        decimal_digits: int = 2,
    ) -> PipelineOutput:
        det = self.detector.detect(image_bgr)
        if det is None:
            return PipelineOutput(detected=False)

        crop_bgr, quality = rectify_odometer(
            image_bgr,
            det.corners,
            target_height=64,
            use_clahe=self.use_clahe,
            auto_orient_red_right=True,
            min_laplacian_variance=self.min_laplacian_variance,
            max_glare_white_ratio=self.max_glare_white_ratio,
        )
        rec = self.recognizer.recognize(crop_bgr)
        split = split_reading(
            rec.raw_digits,
            integer_digits=integer_digits,
            decimal_digits=decimal_digits,
        )
        return PipelineOutput(
            detected=True,
            detection=det,
            quality=quality,
            recognition=rec,
            split=split,
            crop_bgr=crop_bgr,
        )
