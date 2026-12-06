"""Stage 2: Full-res perspective rectification, LAB-CLAHE glare recovery, orientation cue, and quality gate."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityMetrics:
    laplacian_variance: float
    glare_white_ratio: float
    is_blurry: bool
    has_heavy_glare: bool


def order_obb_corners(corners: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
    """Order 4 OBB vertices clockwise [TL, TR, BR, BL] with the longer side horizontal.

    The resulting quadrilateral satisfies width >= height so perspective warping always
    yields a horizontal odometer strip (leaving only a 0-deg vs. 180-deg choice).
    """
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)

    # Sort vertices clockwise around centroid
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]

    # Compare lengths of adjacent edges to determine which axis is the long (horizontal) axis
    edge01 = float(np.linalg.norm(pts[1] - pts[0]))
    edge12 = float(np.linalg.norm(pts[2] - pts[1]))
    if edge12 > edge01:
        # Rotate vertex indices by 1 so edge (0->1) is the longer edge
        pts = np.roll(pts, -1, axis=0)

    # Pick consistent canonical 0-deg orientation:
    # Prefer top-left -> top-right going mostly left-to-right (dx > 0), or top-to-bottom (dy > 0) if vertical.
    vec = pts[1] - pts[0]
    if abs(vec[0]) >= abs(vec[1]):
        if vec[0] < 0:
            pts = np.roll(pts, 2, axis=0)
    else:
        if vec[1] < 0:
            pts = np.roll(pts, 2, axis=0)

    return pts.astype(np.float32)


def expand_quad(corners: np.ndarray, pad_x: float = 0.04, pad_y: float = 0.08) -> np.ndarray:
    """Expand an ordered [TL, TR, BR, BL] quad outward along its local horizontal/vertical axes."""
    tl, tr, br, bl = corners
    top_vec = tr - tl
    bot_vec = br - bl
    left_vec = bl - tl
    right_vec = br - tr

    new_tl = tl - pad_x * top_vec - pad_y * left_vec
    new_tr = tr + pad_x * top_vec - pad_y * right_vec
    new_br = br + pad_x * bot_vec + pad_y * right_vec
    new_bl = bl - pad_x * bot_vec + pad_y * left_vec
    return np.stack([new_tl, new_tr, new_br, new_bl], axis=0).astype(np.float32)


def apply_lab_clahe(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance contrast on the LAB luminance channel while preserving red/black chroma."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def compute_quality_metrics(
    crop_bgr: np.ndarray,
    min_laplacian_variance: float = 35.0,
    max_glare_white_ratio: float = 0.35,
) -> QualityMetrics:
    """Compute blur (Laplacian variance) and washed-out glare ratio on a rectified odometer crop."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    glare_mask = (v_ch >= 240) & (s_ch <= 35)
    glare_ratio = float(glare_mask.mean())

    return QualityMetrics(
        laplacian_variance=lap_var,
        glare_white_ratio=glare_ratio,
        is_blurry=lap_var < min_laplacian_variance,
        has_heavy_glare=glare_ratio > max_glare_white_ratio,
    )


def compute_red_on_right_score(crop_bgr: np.ndarray) -> float:
    """Return a score in [-1, +1] indicating whether red decimal digits/frame lie on the right.

    Uses the CIE LAB `a*` (green-to-red) channel difference between the right and left thirds
    of the inner crop, which automatically cancels global warm/cool lighting casts and works
    reliably even on faded pink digits or under hazy glare.

    Positive => red decimals are on the right (upright 0-deg orientation).
    Negative => red decimals are on the left (likely upside-down 180-deg orientation).
    """
    h, w = crop_bgr.shape[:2]
    margin_y = max(0, int(h * 0.08))
    margin_x = max(0, int(w * 0.03))
    inner = crop_bgr[margin_y : max(margin_y + 1, h - margin_y), margin_x : max(margin_x + 1, w - margin_x)]

    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)
    a_ch = lab[:, :, 1].astype(np.float32)

    inner_w = a_ch.shape[1]
    split_w = max(1, int(inner_w * 0.38))
    left_a = float(a_ch[:, :split_w].mean())
    right_a = float(a_ch[:, inner_w - split_w :].mean())
    diff = right_a - left_a
    # Smoothly normalize into [-1, +1] (typical upright meters have diff ~ +2 to +18)
    return float(np.tanh(diff / 4.0))


def rectify_odometer(
    image_bgr: np.ndarray,
    corners: np.ndarray | list[tuple[float, float]],
    target_height: int = 64,
    pad_x: float = 0.04,
    pad_y: float = 0.08,
    use_clahe: bool = True,
    auto_orient_red_right: bool = False,
    min_laplacian_variance: float = 35.0,
    max_glare_white_ratio: float = 0.35,
) -> tuple[np.ndarray, QualityMetrics]:
    """Warp an OBB odometer crop from the full-resolution image into a horizontal strip."""
    ordered = order_obb_corners(corners)
    padded = expand_quad(ordered, pad_x=pad_x, pad_y=pad_y)

    width_top = float(np.linalg.norm(padded[1] - padded[0]))
    width_bot = float(np.linalg.norm(padded[2] - padded[3]))
    height_left = float(np.linalg.norm(padded[3] - padded[0]))
    height_right = float(np.linalg.norm(padded[2] - padded[1]))

    src_w = max(width_top, width_bot, 1.0)
    src_h = max(height_left, height_right, 1.0)
    aspect = max(1.0, min(12.0, src_w / src_h))

    dst_h = max(16, int(target_height))
    dst_w = max(32, int(round(dst_h * aspect)))
    dst_pts = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(padded, dst_pts)
    warped = cv2.warpPerspective(
        image_bgr,
        matrix,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if auto_orient_red_right and compute_red_on_right_score(warped) < -0.20:
        warped = cv2.rotate(warped, cv2.ROTATE_180)

    # Measure quality BEFORE CLAHE so glare/blur reflect raw image conditions
    quality = compute_quality_metrics(
        warped,
        min_laplacian_variance=min_laplacian_variance,
        max_glare_white_ratio=max_glare_white_ratio,
    )

    if use_clahe:
        warped = apply_lab_clahe(warped)

    return warped, quality
