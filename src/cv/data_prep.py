"""Dataset filename parsing, Mask-to-OBB conversion, and leak-free grouped splitting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.cv.rectifier import order_obb_corners

# Unified `id_<id>_value_<int>_<dec>[_<seq>]` pattern used by both IEEE DataPort and condo photos
_ID_VALUE_PATTERN = re.compile(
    r"^id_(?P<meter_id>\d+)_value_(?P<int_part>\d+)_(?P<dec_part>\d+)(?:_(?P<seq>\d+))?$",
    re.IGNORECASE,
)

# Short condo format fallback: <unit_id>_<digits>[_<seq>]
_SHORT_CONDO_PATTERN = re.compile(
    r"^(?P<meter_id>[A-Za-z0-9-]+)_(?P<reading>\d{4,10})(?:_(?P<seq>\d+))?$"
)


@dataclass(frozen=True)
class ParsedSample:
    path: Path
    meter_id: str
    reading_digits: str
    integer_str: str
    decimal_str: str
    integer_digits: int
    decimal_digits: int
    source: str = "condo"
    sequence: str | None = None


def parse_ieee_filename(image_path: str | Path) -> ParsedSample:
    """Parse IEEE DataPort `id_<id>_value_<int>_<dec>.jpg` into a zero-padded 8-digit reading.

    Handles both standard 5+3 Russian meters (padding integer to 5 digits and right-padding
    decimals to 3 digits, e.g., `273_47` -> `00273470`) and 4+4 meters (e.g., `45_2676` -> `00452676`).
    """
    path = Path(image_path)
    match = _ID_VALUE_PATTERN.match(path.stem)
    if not match:
        raise ValueError(
            f"Filename '{path.name}' does not match IEEE format 'id_<id>_value_<int>_<dec>.<ext>'"
        )

    meter_id = match.group("meter_id")
    raw_int = match.group("int_part")
    raw_dec = match.group("dec_part")

    if len(raw_dec) == 4:
        # Rare 4+4 meter (e.g., id_664_value_45_2676.jpg -> 0045 + 2676)
        integer_digits, decimal_digits = 4, 4
        integer_str = raw_int.zfill(4)
        decimal_str = raw_dec
    else:
        integer_digits, decimal_digits = 5, 3
        integer_str = raw_int.zfill(5)
        decimal_str = raw_dec.ljust(3, "0")

    return ParsedSample(
        path=path,
        meter_id=f"ieee_{meter_id}",
        reading_digits=f"{integer_str}{decimal_str}",
        integer_str=integer_str,
        decimal_str=decimal_str,
        integer_digits=integer_digits,
        decimal_digits=decimal_digits,
        source="ieee",
        sequence=match.group("seq"),
    )


def parse_condo_filename(
    image_path: str | Path,
    integer_digits: int = 4,
    decimal_digits: int = 2,
) -> ParsedSample:
    """Parse condominium photo filenames into a 4+2 (6-digit) reading.

    Supports both:
    - `id_<nn>_value_<XXXX>_<YY>[_<seq>].<ext>` (e.g., `id_01_value_0006_41.JPEG`)
    - `<nn>_<XXXXYY>[_<seq>].<ext>` (e.g., `07_055487_01.jpg`)
    """
    path = Path(image_path)

    match_val = _ID_VALUE_PATTERN.match(path.stem)
    if match_val:
        meter_id = match_val.group("meter_id").zfill(2)
        int_str = match_val.group("int_part").zfill(integer_digits)
        dec_str = match_val.group("dec_part").ljust(decimal_digits, "0")[:decimal_digits]
        return ParsedSample(
            path=path,
            meter_id=f"unit_{meter_id}",
            reading_digits=f"{int_str}{dec_str}",
            integer_str=int_str,
            decimal_str=dec_str,
            integer_digits=integer_digits,
            decimal_digits=decimal_digits,
            source="condo",
            sequence=match_val.group("seq"),
        )

    match_short = _SHORT_CONDO_PATTERN.match(path.stem)
    if match_short:
        reading = match_short.group("reading")
        int_str = reading[:integer_digits]
        dec_str = reading[integer_digits : integer_digits + decimal_digits]
        return ParsedSample(
            path=path,
            meter_id=match_short.group("meter_id"),
            reading_digits=reading,
            integer_str=int_str,
            decimal_str=dec_str,
            integer_digits=integer_digits,
            decimal_digits=decimal_digits,
            source="condo",
            sequence=match_short.group("seq"),
        )

    raise ValueError(
        f"Filename '{path.name}' does not match 'id_<nn>_value_<XXXX>_<YY>.<ext>' "
        "or '<unit>_<digits>[_<seq>].<ext>'"
    )


def parse_meter_filename(
    image_path: str | Path,
    source: Literal["auto", "ieee", "condo"] = "auto",
    condo_integer_digits: int = 4,
    condo_decimal_digits: int = 2,
) -> ParsedSample:
    """Parse an IEEE DataPort or condominium filename into structured reading metadata."""
    path = Path(image_path)
    if source == "ieee":
        return parse_ieee_filename(path)
    if source == "condo":
        return parse_condo_filename(path, condo_integer_digits, condo_decimal_digits)

    # Auto-detect by parent folder name first, then by pattern
    parts_lower = {p.lower() for p in path.parts}
    if "condo" in parts_lower:
        return parse_condo_filename(path, condo_integer_digits, condo_decimal_digits)
    if "ieee_dataport" in parts_lower or "ieee" in parts_lower:
        return parse_ieee_filename(path)

    # Fallback when no folder hint is present:
    # Leading-zero 4-digit integer + 2-digit decimal (e.g., id_01_value_0006_41) -> condo
    match_val = _ID_VALUE_PATTERN.match(path.stem)
    if match_val:
        raw_int = match_val.group("int_part")
        raw_dec = match_val.group("dec_part")
        if len(raw_int) == condo_integer_digits and raw_int.startswith("0") and len(raw_dec) == condo_decimal_digits:
            return parse_condo_filename(path, condo_integer_digits, condo_decimal_digits)
        return parse_ieee_filename(path)

    return parse_condo_filename(path, condo_integer_digits, condo_decimal_digits)


def mask_to_obb_corners(mask_gray: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Extract ordered [TL, TR, BR, BL] OBB pixel corners from a binary odometer mask."""
    if mask_gray.ndim == 3:
        mask_gray = cv2.cvtColor(mask_gray, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(mask_gray, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No foreground contour found in segmentation mask.")

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 10.0:
        raise ValueError("Largest foreground contour is too small to form a valid OBB.")

    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)
    ordered = order_obb_corners(box)

    h, w = binary.shape[:2]
    ordered[:, 0] = np.clip(ordered[:, 0], 0.0, float(w - 1))
    ordered[:, 1] = np.clip(ordered[:, 1], 0.0, float(h - 1))
    return ordered.astype(np.float32)


def corners_to_yolo_obb_line(
    corners: np.ndarray,
    img_width: int,
    img_height: int,
    class_id: int = 0,
) -> str:
    """Convert pixel OBB corners (4, 2) into a normalized Ultralytics YOLO-OBB annotation line."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    xs = np.clip(pts[:, 0] / float(img_width), 0.0, 1.0)
    ys = np.clip(pts[:, 1] / float(img_height), 0.0, 1.0)
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(xs, ys))
    return f"{class_id} {coords}"


def grouped_train_val_test_split(
    samples: Sequence[ParsedSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[ParsedSample]]:
    """Split samples into train/val/test grouped strictly by `meter_id` (zero physical-meter leakage)."""
    if not samples:
        return {"train": [], "val": [], "test": []}

    test_ratio = round(1.0 - train_ratio - val_ratio, 6)
    if test_ratio <= 0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0")

    indices = np.arange(len(samples))
    groups = np.array([s.meter_id for s in samples])

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, holdout_idx = next(gss_outer.split(indices, groups=groups))

    holdout_groups = groups[holdout_idx]
    val_share_of_holdout = val_ratio / (val_ratio + test_ratio)
    gss_inner = GroupShuffleSplit(
        n_splits=1, test_size=1.0 - val_share_of_holdout, random_state=seed + 1
    )
    val_rel, test_rel = next(gss_inner.split(holdout_idx, groups=holdout_groups))
    val_idx = holdout_idx[val_rel]
    test_idx = holdout_idx[test_rel]

    return {
        "train": [samples[i] for i in sorted(train_idx)],
        "val": [samples[i] for i in sorted(val_idx)],
        "test": [samples[i] for i in sorted(test_idx)],
    }
