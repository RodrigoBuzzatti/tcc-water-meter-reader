"""Stage 3: Dual 0/180-deg upright resolver and digit sequence recognition (PARSeq / CRNN)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecognitionResult:
    raw_digits: str
    char_confidences: list[float]
    orientation_degrees: int  # 0 or 180 chosen by upright resolver
    red_on_right_score: float


class DigitRecognizer:
    """Unified recognizer interface for PARSeq & CRNN (PyTorch / ONNX, implemented in Phase 3)."""

    def __init__(
        self,
        model_path: str,
        dual_orientation_check: bool = True,
        red_on_right_bonus: float = 0.10,
    ) -> None:
        self.model_path = model_path
        self.dual_orientation_check = dual_orientation_check
        self.red_on_right_bonus = red_on_right_bonus

    def recognize(self, rectified_crop_bgr: Any) -> RecognitionResult:
        raise NotImplementedError("DigitRecognizer.recognize will be implemented in Phase 3.")
