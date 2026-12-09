"""Unit tests for CRNN CTC decoding, PARSeq digit-only decoding, upright resolver, and metrics."""

import numpy as np
import torch

from src.cv.crnn import MeterCRNN, ctc_greedy_decode, encode_digits_ctc
from src.cv.metrics import compute_cer, evaluate_predictions, levenshtein_distance
from src.cv.recognizer import (
    DigitRecognizer,
    decode_crnn_logits_np,
    decode_parseq_digit_logits,
    preprocess_strip_bgr,
)


def test_parseq_digit_only_decoder_ignores_letters_and_stops_at_eos() -> None:
    # 5 timesteps, 95 classes: step0='0'(1), step1='5'(6), step2='9'(10), step3=[E](0), step4='2'(3)
    # Give a letter class (index 20) huge logit to verify digit-only slicing ignores it!
    logits = np.full((5, 95), -5.0, dtype=np.float32)
    logits[:, 20] = 50.0  # Non-digit letter should be masked out
    logits[0, 1] = 8.0   # '0'
    logits[1, 6] = 8.0   # '5'
    logits[2, 10] = 8.0  # '9'
    logits[3, 0] = 8.0   # [E]
    logits[4, 3] = 8.0   # '2' after EOS -> ignored

    digits, confs = decode_parseq_digit_logits(logits)
    assert digits == "059"
    assert len(confs) == 3
    assert all(c > 0.99 for c in confs)


def test_crnn_forward_shape_and_ctc_decoder() -> None:
    model = MeterCRNN()
    x = torch.randn(2, 3, 32, 128)
    out = model(x)
    assert out.shape == (2, 32, 11)
    assert encode_digits_ctc("059") == [1, 6, 10]

    # Build synthetic CTC logits: blank, '1', '1', blank, '1', '2' -> "112"
    logits = np.full((6, 11), -6.0, dtype=np.float32)
    logits[0, 0] = 6.0  # blank
    logits[1, 2] = 6.0  # '1'
    logits[2, 2] = 7.0  # '1' repeated -> collapse
    logits[3, 0] = 6.0  # blank
    logits[4, 2] = 6.0  # '1' new char
    logits[5, 3] = 6.0  # '2'

    txt_np, confs_np = decode_crnn_logits_np(logits)
    assert txt_np == "112"
    assert len(confs_np) == 3

    torch_dec = ctc_greedy_decode(torch.from_numpy(logits).unsqueeze(0))
    assert torch_dec[0][0] == "112"


def test_dual_orientation_resolver_prefers_upright() -> None:
    rec = DigitRecognizer(backend="parseq_onnx", dual_orientation_check=True, red_on_right_bonus=0.10)
    # Create strip with red on LEFT (upside down -> red_0 < 0, red_180 > 0)
    strip = np.full((64, 240, 3), 230, dtype=np.uint8)
    strip[:, 10:70] = (20, 20, 220)

    call_idx = {"n": 0}

    def fake_infer(_crop: np.ndarray) -> tuple[str, list[float]]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return "999999", [0.60] * 6
        return "012818", [0.95] * 6

    rec._infer_single_strip = fake_infer  # type: ignore[method-assign]
    out = rec.recognize(strip)
    assert out.orientation_degrees == 180
    assert out.raw_digits == "012818"
    assert out.red_on_right_score > 0.5


def test_preprocess_and_metrics() -> None:
    crop = np.zeros((64, 240, 3), dtype=np.uint8)
    tensor = preprocess_strip_bgr(crop)
    assert tensor.shape == (1, 3, 32, 128)
    assert np.isclose(tensor.min(), -1.0)

    assert levenshtein_distance("012818", "012819") == 1
    assert np.isclose(compute_cer(["012818"], ["012819"]), 1.0 / 6.0)
    m = evaluate_predictions(["012818", "055499"], ["012818", "055487"], [4, 4])
    assert m["full_exact_match"] == 0.5
    assert m["integer_exact_match"] == 1.0
    assert m["mae_m3"] == 0.0
