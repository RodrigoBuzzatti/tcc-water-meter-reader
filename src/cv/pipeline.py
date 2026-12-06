"""End-to-end Computer Vision pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.cv.detector import OBBDetection, OdometerDetector
from src.cv.recognizer import DigitRecognizer, RecognitionResult
from src.cv.rectifier import QualityMetrics
from src.cv.splitter import SplitReading


@dataclass(frozen=True)
class PipelineOutput:
    detected: bool
    detection: OBBDetection | None = None
    quality: QualityMetrics | None = None
    recognition: RecognitionResult | None = None
    split: SplitReading | None = None
    crop_bgr: Any = None


class MeterReaderPipeline:
    """Orchestrates Stage 1 (OBB) -> Stage 2 (Warp/CLAHE) -> Stage 3 (STR) -> Stage 4 (Split)."""

    def __init__(self, detector: OdometerDetector, recognizer: DigitRecognizer) -> None:
        self.detector = detector
        self.recognizer = recognizer

    def predict(
        self,
        image_bgr: Any,
        integer_digits: int = 4,
        decimal_digits: int = 2,
    ) -> PipelineOutput:
        raise NotImplementedError("MeterReaderPipeline.predict will be implemented in Phase 3.")
