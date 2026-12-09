"""Stage 3: Dual 0/180-deg upright resolver and digit sequence recognition (PARSeq & CRNN, PyTorch/ONNX)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from src.config import PROJECT_ROOT
from src.cv.rectifier import compute_red_on_right_score

PARSEQ_DIGITS = "0123456789"  # Matches PARSeq tokenizer indices 1..10 (index 0 is [E] EOS)
TORCH_HUB_DIR = PROJECT_ROOT / ".torch_hub"


@dataclass(frozen=True)
class RecognitionResult:
    raw_digits: str
    char_confidences: list[float]
    orientation_degrees: int  # 0 or 180 chosen by upright resolver
    red_on_right_score: float


def preprocess_strip_bgr(
    crop_bgr: np.ndarray,
    width: int = 128,
    height: int = 32,
) -> np.ndarray:
    """Convert BGR odometer crop to `(1, 3, height, width)` float32 RGB tensor normalized to [-1, 1]."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def decode_parseq_digit_logits(logits_2d: np.ndarray, max_len: int = 12) -> tuple[str, list[float]]:
    """Decode `(T, C)` PARSeq logits restricted strictly to `[E]` (idx 0) and digits `0-9` (idx 1..10)."""
    digit_logits = logits_2d[:max_len, :11]
    probs = _softmax_np(digit_logits, axis=-1)
    pred_ids = np.argmax(probs, axis=-1)

    chars: list[str] = []
    confs: list[float] = []
    for step, token_id in enumerate(pred_ids.tolist()):
        if token_id == 0:  # [E] EOS
            break
        chars.append(PARSEQ_DIGITS[token_id - 1])
        confs.append(float(probs[step, token_id]))
    return "".join(chars), confs


def decode_crnn_logits_np(logits_2d: np.ndarray) -> tuple[str, list[float]]:
    """Pure-NumPy greedy CTC decoder for `(T, 11)` CRNN logits (0 = blank, 1..10 = '0'..'9')."""
    probs = _softmax_np(logits_2d, axis=-1)
    pred_ids = np.argmax(probs, axis=-1).tolist()
    max_probs = np.max(probs, axis=-1).tolist()

    chars: list[str] = []
    confs: list[float] = []
    prev = 0
    run_probs: list[float] = []

    for idx, p in zip(pred_ids, max_probs):
        if idx == 0:
            if run_probs and confs:
                confs[-1] = max(run_probs)
                run_probs = []
            prev = 0
            continue
        if idx != prev:
            if run_probs and confs:
                confs[-1] = max(run_probs)
            chars.append(PARSEQ_DIGITS[idx - 1])
            confs.append(float(p))
            run_probs = [float(p)]
            prev = idx
        else:
            run_probs.append(float(p))

    if run_probs and confs:
        confs[-1] = max(run_probs)
    return "".join(chars), confs


def load_parseq_model(
    arch: str = "parseq_tiny",
    checkpoint_path: str | Path | None = None,
    device: str = "cpu",
    pretrained: bool = True,
) -> Any:
    """Load PARSeq from the local `.torch_hub` cache (offline-safe) and optional fine-tuned checkpoint."""
    import torch

    os.environ["TORCH_HOME"] = str(TORCH_HUB_DIR)
    hub_dir = TORCH_HUB_DIR / "hub"
    torch.hub.set_dir(str(hub_dir))

    local_repos = sorted(hub_dir.glob("baudm_parseq_*")) if hub_dir.exists() else []
    if local_repos:
        model = torch.hub.load(
            str(local_repos[0]), arch, pretrained=pretrained, source="local", trust_repo=True
        )
    else:
        model = torch.hub.load("baudm/parseq", arch, pretrained=pretrained, trust_repo=True)

    if checkpoint_path is not None:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=True)

    model.to(device)
    model.eval()
    return model


class DigitRecognizer:
    """Unified digit recognizer supporting PARSeq/CRNN across PyTorch and ONNX Runtime backends."""

    def __init__(
        self,
        backend: Literal["parseq_pt", "parseq_onnx", "crnn_pt", "crnn_onnx"] = "parseq_onnx",
        model_path: str | Path | None = None,
        parseq_arch: str = "parseq_tiny",
        device: str = "cpu",
        dual_orientation_check: bool = True,
        red_on_right_bonus: float = 0.10,
    ) -> None:
        self.backend = backend
        self.model_path = Path(model_path) if model_path is not None else None
        self.parseq_arch = parseq_arch
        self.device = device
        self.dual_orientation_check = dual_orientation_check
        self.red_on_right_bonus = float(red_on_right_bonus)
        self._model: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._ort_session is not None:
            return

        if self.backend == "parseq_pt":
            self._model = load_parseq_model(
                arch=self.parseq_arch,
                checkpoint_path=self.model_path,
                device=self.device,
                pretrained=(self.model_path is None),
            )
        elif self.backend == "crnn_pt":
            import torch
            from src.cv.crnn import MeterCRNN

            if self.model_path is None or not self.model_path.exists():
                raise FileNotFoundError(f"CRNN checkpoint not found: {self.model_path}")
            model = MeterCRNN()
            ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self._model = model
        elif self.backend in ("parseq_onnx", "crnn_onnx"):
            import onnxruntime as ort

            if self.model_path is None or not self.model_path.exists():
                raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
            providers = ["CPUExecutionProvider"]
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
            self._ort_input_name = self._ort_session.get_inputs()[0].name
        else:
            raise ValueError(f"Unsupported recognizer backend: {self.backend}")

    def _infer_single_strip(self, crop_bgr: np.ndarray) -> tuple[str, list[float]]:
        self._ensure_loaded()
        inp = preprocess_strip_bgr(crop_bgr)

        if self.backend == "parseq_pt":
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(inp).to(self.device)
                logits = self._model(tensor)[0].detach().cpu().numpy()
            return decode_parseq_digit_logits(logits)

        if self.backend == "crnn_pt":
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(inp).to(self.device)
                logits = self._model(tensor)[0].detach().cpu().numpy()
            return decode_crnn_logits_np(logits)

        if self.backend == "parseq_onnx":
            logits = self._ort_session.run(None, {self._ort_input_name: inp})[0][0]
            return decode_parseq_digit_logits(logits)

        logits = self._ort_session.run(None, {self._ort_input_name: inp})[0][0]
        return decode_crnn_logits_np(logits)

    def recognize(self, rectified_crop_bgr: np.ndarray) -> RecognitionResult:
        """Recognize digits, optionally evaluating both 0-deg and 180-deg orientations."""
        digits_0, confs_0 = self._infer_single_strip(rectified_crop_bgr)
        red_0 = compute_red_on_right_score(rectified_crop_bgr)

        if not self.dual_orientation_check:
            return RecognitionResult(
                raw_digits=digits_0,
                char_confidences=confs_0,
                orientation_degrees=0,
                red_on_right_score=red_0,
            )

        mean_0 = float(np.mean(confs_0)) if confs_0 else 0.0
        score_0 = mean_0 + self.red_on_right_bonus * red_0

        flipped = cv2.rotate(rectified_crop_bgr, cv2.ROTATE_180)
        digits_180, confs_180 = self._infer_single_strip(flipped)
        red_180 = -red_0
        mean_180 = float(np.mean(confs_180)) if confs_180 else 0.0
        score_180 = mean_180 + self.red_on_right_bonus * red_180

        if score_180 > score_0:
            return RecognitionResult(
                raw_digits=digits_180,
                char_confidences=confs_180,
                orientation_degrees=180,
                red_on_right_score=red_180,
            )

        return RecognitionResult(
            raw_digits=digits_0,
            char_confidences=confs_0,
            orientation_degrees=0,
            red_on_right_score=red_0,
        )
