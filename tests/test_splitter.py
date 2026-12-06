"""Unit tests for integer/decimal meter reading splitting."""

from src.cv.splitter import split_reading


def test_condo_4_plus_2_exact_match() -> None:
    res = split_reading("055487", integer_digits=4, decimal_digits=2)
    assert res.length_matched is True
    assert res.integer_str == "0554"
    assert res.decimal_str == "87"
    assert res.integer_m3 == 554
    assert res.full_value_m3 == 554.87


def test_ieee_5_plus_3_exact_match() -> None:
    res = split_reading("00309531", integer_digits=5, decimal_digits=3)
    assert res.length_matched is True
    assert res.integer_str == "00309"
    assert res.decimal_str == "531"
    assert res.integer_m3 == 309
    assert res.full_value_m3 == 309.531


def test_length_mismatch_flagged() -> None:
    res = split_reading("05548", integer_digits=4, decimal_digits=2)
    assert res.length_matched is False
    assert res.integer_m3 == 554
    assert res.decimal_str == "8"


def test_short_string_cannot_parse_integer() -> None:
    res = split_reading("12", integer_digits=4, decimal_digits=2)
    assert res.length_matched is False
    assert res.integer_m3 is None
    assert res.full_value_m3 is None
