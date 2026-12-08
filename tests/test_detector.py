"""Unit tests for OdometerDetector OBB extraction and center-zoom coordinate mapping."""

from types import SimpleNamespace

import numpy as np

from src.cv.detector import OdometerDetector, extract_best_obb_from_result


def _fake_result(polys: list[list[list[float]]], confs: list[float]) -> SimpleNamespace:
    obb = SimpleNamespace(
        xyxyxyxy=np.asarray(polys, dtype=np.float32),
        conf=np.asarray(confs, dtype=np.float32),
        __len__=lambda self=None: len(confs),
    )
    # Attach proper len via a small class
    class _OBB:
        def __init__(self) -> None:
            self.xyxyxyxy = np.asarray(polys, dtype=np.float32)
            self.conf = np.asarray(confs, dtype=np.float32)

        def __len__(self) -> int:
            return len(confs)

    return SimpleNamespace(obb=_OBB())


def test_extract_best_obb_picks_highest_conf_and_applies_offset() -> None:
    poly_low = [[10, 10], [50, 10], [50, 25], [10, 25]]
    poly_high = [[100, 200], [300, 200], [300, 250], [100, 250]]
    res = _fake_result([poly_low, poly_high], [0.42, 0.91])

    det = extract_best_obb_from_result(
        res, conf_threshold=0.35, offset_xy=(50.0, 25.0), used_center_zoom=True
    )
    assert det is not None
    assert np.isclose(det.confidence, 0.91)
    assert det.used_center_zoom is True
    xs = [c[0] for c in det.corners]
    ys = [c[1] for c in det.corners]
    assert np.isclose(min(xs), 150.0)
    assert np.isclose(max(xs), 350.0)
    assert np.isclose(min(ys), 225.0)
    assert np.isclose(max(ys), 275.0)


def test_extract_best_obb_below_threshold_returns_none() -> None:
    res = _fake_result([[[10, 10], [50, 10], [50, 25], [10, 25]]], [0.20])
    assert extract_best_obb_from_result(res, conf_threshold=0.35) is None


def test_detector_center_zoom_retry_translates_coordinates() -> None:
    detector = OdometerDetector(
        model_path="dummy.pt", conf_threshold=0.35, enable_center_zoom_retry=True, center_zoom_fraction=0.5
    )
    calls = {"n": 0}

    def fake_predict(img: np.ndarray) -> SimpleNamespace:
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake_result([], [])
        # On 50% center crop of 400x400 -> crop origin is (100, 100)
        return _fake_result([[[20, 40], [120, 40], [120, 70], [20, 70]]], [0.88])

    detector._predict_single = fake_predict  # type: ignore[method-assign]
    det = detector.detect(np.zeros((400, 400, 3), dtype=np.uint8))
    assert calls["n"] == 2
    assert det is not None
    assert det.used_center_zoom is True
    xs = [c[0] for c in det.corners]
    ys = [c[1] for c in det.corners]
    assert np.isclose(min(xs), 120.0)
    assert np.isclose(max(xs), 220.0)
    assert np.isclose(min(ys), 140.0)
    assert np.isclose(max(ys), 170.0)
