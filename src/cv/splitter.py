"""Integer vs. decimal digit splitter supporting 4+2 (condo) and 5+3 (IEEE DataPort) meters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SplitReading:
    raw_digits: str
    integer_str: str
    decimal_str: str
    integer_m3: int | None
    full_value_m3: float | None
    length_matched: bool
    expected_length: int


def split_reading(
    raw_digits: str,
    integer_digits: int = 4,
    decimal_digits: int = 2,
) -> SplitReading:
    """Split a recognized digit string into integer cubic meters and decimal fractional digits."""
    cleaned = "".join(ch for ch in raw_digits if ch.isdigit())
    expected_length = integer_digits + decimal_digits

    if len(cleaned) == expected_length:
        integer_str = cleaned[:integer_digits]
        decimal_str = cleaned[integer_digits:]
        integer_m3 = int(integer_str)
        full_value_m3 = float(f"{integer_str}.{decimal_str}") if decimal_digits > 0 else float(integer_m3)
        return SplitReading(
            raw_digits=cleaned,
            integer_str=integer_str,
            decimal_str=decimal_str,
            integer_m3=integer_m3,
            full_value_m3=full_value_m3,
            length_matched=True,
            expected_length=expected_length,
        )

    # Best-effort fallback when length does not match expected meter format
    integer_str = cleaned[:integer_digits]
    decimal_str = cleaned[integer_digits : integer_digits + decimal_digits]
    integer_m3 = int(integer_str) if len(integer_str) == integer_digits else None
    full_value_m3 = (
        float(f"{integer_str}.{decimal_str}")
        if integer_m3 is not None and decimal_str
        else (float(integer_m3) if integer_m3 is not None else None)
    )
    return SplitReading(
        raw_digits=cleaned,
        integer_str=integer_str,
        decimal_str=decimal_str,
        integer_m3=integer_m3,
        full_value_m3=full_value_m3,
        length_matched=False,
        expected_length=expected_length,
    )
