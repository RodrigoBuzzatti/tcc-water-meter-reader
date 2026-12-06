"""Unit tests for OBB corner ordering, perspective warp, glare quality gate, and red-on-right cue."""

import cv2
import numpy as np

from src.cv.rectifier import (
    compute_quality_metrics,
    compute_red_on_right_score,
    order_obb_corners,
    rectify_odometer,
)


def test_order_obb_corners_vertical_becomes_horizontal() -> None:
    # Vertical rectangle (width 40, height 200) -> longer side (200) should become edge 0->1
    vertical = [(100, 50), (140, 50), (140, 250), (100, 250)]
    ordered = order_obb_corners(vertical)
    edge01 = np.linalg.norm(ordered[1] - ordered[0])
    edge12 = np.linalg.norm(ordered[2] - ordered[1])
    assert edge01 > edge12
    assert np.isclose(edge01, 200.0)
    assert np.isclose(edge12, 40.0)


def test_red_on_right_score_detects_orientation() -> None:
    strip = np.full((64, 240, 3), 230, dtype=np.uint8)
    # Draw red block on right third (BGR = (20, 20, 220))
    strip[:, 170:230] = (20, 20, 220)
    assert compute_red_on_right_score(strip) > 0.8

    flipped = cv2.rotate(strip, cv2.ROTATE_180)
    assert compute_red_on_right_score(flipped) < -0.8


def test_rectify_odometer_auto_orients_and_returns_horizontal() -> None:
    canvas = np.full((400, 400, 3), 180, dtype=np.uint8)
    # Place a vertical odometer box with red at top (so after 90-deg rotate it would be on left unless flipped)
    canvas[80:140, 180:220] = (20, 20, 220)
    canvas[140:320, 180:220] = (30, 30, 30)
    corners = [(180, 80), (220, 80), (220, 320), (180, 320)]

    crop, quality = rectify_odometer(
        canvas, corners, target_height=64, use_clahe=True, auto_orient_red_right=True
    )
    assert crop.shape[0] == 64
    assert crop.shape[1] > crop.shape[0]
    assert compute_red_on_right_score(crop) > 0.5
    assert quality.laplacian_variance >= 0.0


def test_quality_metrics_flags_heavy_glare() -> None:
    washed_out = np.full((64, 200, 3), 252, dtype=np.uint8)
    q = compute_quality_metrics(washed_out)
    assert q.has_heavy_glare is True
    assert q.is_blurry is True
