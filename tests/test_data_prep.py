"""Unit tests for IEEE/condo filename parsing, Mask-to-OBB conversion, and leak-free splits."""

import numpy as np
import pytest

from src.cv.data_prep import (
    corners_to_yolo_obb_line,
    grouped_train_val_test_split,
    mask_to_obb_corners,
    parse_condo_filename,
    parse_ieee_filename,
    parse_meter_filename,
)


def test_parse_condo_id_value_format() -> None:
    parsed = parse_meter_filename("data/raw/condo/id_01_value_0006_41.JPEG")
    assert parsed.source == "condo"
    assert parsed.meter_id == "unit_01"
    assert parsed.integer_digits == 4
    assert parsed.decimal_digits == 2
    assert parsed.integer_str == "0006"
    assert parsed.decimal_str == "41"
    assert parsed.reading_digits == "000641"

    parsed_seq = parse_condo_filename("id_06_value_0132_88_02.JPEG")
    assert parsed_seq.meter_id == "unit_06"
    assert parsed_seq.reading_digits == "013288"
    assert parsed_seq.sequence == "02"


def test_parse_condo_filename_without_seq() -> None:
    parsed = parse_meter_filename("data/raw/condo/07_055487.jpg")
    assert parsed.meter_id == "07"
    assert parsed.reading_digits == "055487"
    assert parsed.integer_str == "0554"
    assert parsed.decimal_str == "87"
    assert parsed.sequence is None


def test_parse_condo_filename_with_seq() -> None:
    parsed = parse_meter_filename("data/raw/condo/07_055487_02.jpg")
    assert parsed.meter_id == "07"
    assert parsed.reading_digits == "055487"
    assert parsed.sequence == "02"


def test_parse_ieee_5_plus_3_padding() -> None:
    s1 = parse_ieee_filename("id_1000_value_176_881.jpg")
    assert s1.reading_digits == "00176881"
    assert s1.integer_str == "00176"
    assert s1.decimal_str == "881"

    s2 = parse_ieee_filename("id_1005_value_273_47.jpg")
    assert s2.reading_digits == "00273470"
    assert s2.decimal_str == "470"

    s3 = parse_ieee_filename("id_1011_value_567_0.jpg")
    assert s3.reading_digits == "00567000"


def test_parse_ieee_4_plus_4_special_case() -> None:
    s = parse_ieee_filename("id_664_value_45_2676.jpg")
    assert s.integer_digits == 4
    assert s.decimal_digits == 4
    assert s.reading_digits == "00452676"


def test_parse_invalid_filename_raises() -> None:
    with pytest.raises(ValueError):
        parse_meter_filename("random_photo.jpg")


def test_mask_to_obb_and_yolo_format() -> None:
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[80:120, 100:300] = 255
    corners = mask_to_obb_corners(mask)
    assert corners.shape == (4, 2)
    line = corners_to_yolo_obb_line(corners, img_width=400, img_height=200, class_id=0)
    parts = line.split()
    assert len(parts) == 9
    assert parts[0] == "0"
    coords = [float(v) for v in parts[1:]]
    assert all(0.0 <= v <= 1.0 for v in coords)


def test_grouped_split_has_zero_leakage() -> None:
    samples = [
        parse_meter_filename(f"unit{u:02d}_055487_{k:02d}.jpg")
        for u in range(1, 21)
        for k in range(1, 4)
    ]
    splits = grouped_train_val_test_split(samples, train_ratio=0.70, val_ratio=0.15, seed=42)
    ids_tr = {s.meter_id for s in splits["train"]}
    ids_va = {s.meter_id for s in splits["val"]}
    ids_te = {s.meter_id for s in splits["test"]}
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(samples)
    assert not (ids_tr & ids_va)
    assert not (ids_tr & ids_te)
    assert not (ids_va & ids_te)
