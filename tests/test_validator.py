"""Unit tests for billing-aware confidence and temporal validation."""

from datetime import date

from src.api.validator import ValidationStatus, validate_reading


def test_ok_when_all_high_confidence() -> None:
    res = validate_reading(
        detected=True,
        detector_confidence=0.95,
        integer_m3=554,
        length_matched=True,
        char_confidences=[0.99, 0.98, 0.96, 0.94, 0.92, 0.91],
        integer_digits=4,
        previous_integer_m3=550,
        previous_date=date(2026, 12, 1),
        current_date=date(2026, 12, 8),
    )
    assert res.status == ValidationStatus.OK
    assert res.delta_m3 == 4
    assert res.warnings == []
    assert res.info_notes == []


def test_ok_with_soft_note_when_only_red_decimal_is_low_confidence() -> None:
    res = validate_reading(
        detected=True,
        detector_confidence=0.96,
        integer_m3=554,
        length_matched=True,
        char_confidences=[0.99, 0.97, 0.95, 0.93, 0.88, 0.61],
        integer_digits=4,
        previous_integer_m3=551,
    )
    assert res.status == ValidationStatus.OK
    assert res.warnings == []
    assert len(res.info_notes) == 1


def test_low_confidence_when_integer_digit_uncertain() -> None:
    res = validate_reading(
        detected=True,
        detector_confidence=0.95,
        integer_m3=554,
        length_matched=True,
        char_confidences=[0.99, 0.97, 0.72, 0.95, 0.92, 0.91],
        integer_digits=4,
    )
    assert res.status == ValidationStatus.LOW_CONFIDENCE
    assert len(res.warnings) >= 1


def test_anomaly_decrease_flagged() -> None:
    res = validate_reading(
        detected=True,
        detector_confidence=0.95,
        integer_m3=540,
        length_matched=True,
        char_confidences=[0.99, 0.98, 0.97, 0.96, 0.95, 0.94],
        integer_digits=4,
        previous_integer_m3=554,
    )
    assert res.status == ValidationStatus.ANOMALY_DECREASE
    assert res.delta_m3 == -14


def test_rollover_detected_near_9999() -> None:
    res = validate_reading(
        detected=True,
        detector_confidence=0.95,
        integer_m3=12,
        length_matched=True,
        char_confidences=[0.99, 0.98, 0.97, 0.96, 0.95, 0.94],
        integer_digits=4,
        previous_integer_m3=9995,
    )
    assert res.status == ValidationStatus.ROLLOVER_DETECTED
    assert res.delta_m3 == 17


def test_anomaly_spike_flagged() -> None:
    res = validate_reading(
        detected=True,
        detector_confidence=0.96,
        integer_m3=620,
        length_matched=True,
        char_confidences=[0.99, 0.98, 0.97, 0.96, 0.95, 0.94],
        integer_digits=4,
        previous_integer_m3=554,
        previous_date=date(2026, 12, 1),
        current_date=date(2026, 12, 8),
    )
    assert res.status == ValidationStatus.ANOMALY_SPIKE
    assert res.delta_m3 == 66


def test_no_detection_with_glare_warning() -> None:
    res = validate_reading(
        detected=False,
        detector_confidence=None,
        integer_m3=None,
        length_matched=False,
        char_confidences=[],
        has_heavy_glare=True,
    )
    assert res.status == ValidationStatus.NO_DETECTION
    assert len(res.warnings) == 2
