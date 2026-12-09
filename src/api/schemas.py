"""Pydantic API schemas for prediction, persistence, and history queries."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field

from src.api.validator import ValidationStatus


class UnitOut(BaseModel):
    id: str
    label: str
    integer_digits: int = 4
    decimal_digits: int = 2
    last_integer_m3: int | None = None
    last_reading_date: date | None = None
    read_on_date: bool = False


class PredictResponse(BaseModel):
    temp_image_id: str
    unit_id: str
    reading_date: date
    recognizer_used: str = "parseq"
    detected: bool
    used_center_zoom: bool = False
    detector_confidence: float | None = None
    orientation_degrees: int | None = None
    raw_digits: str = ""
    integer_str: str = ""
    decimal_str: str = ""
    integer_m3: int | None = None
    full_value_m3: float | None = None
    char_confidences: list[float] = Field(default_factory=list)
    min_int_confidence: float | None = None
    min_dec_confidence: float | None = None
    previous_integer_m3: int | None = None
    previous_reading_date: date | None = None
    delta_m3: int | None = None
    validation_status: ValidationStatus
    warnings: list[str] = Field(default_factory=list)
    info_notes: list[str] = Field(default_factory=list)
    will_overwrite_same_day: bool = False
    crop_preview_base64: str | None = None
    latency_ms: float = 0.0


class ReadingCreate(BaseModel):
    unit_id: str
    reading_date: date
    temp_image_id: str | None = None
    raw_digits: str
    predicted_raw_digits: str = ""
    integer_m3: int
    full_value_m3: float
    detector_confidence: float | None = None
    min_int_confidence: float | None = None
    min_dec_confidence: float | None = None
    validation_status: ValidationStatus = ValidationStatus.OK
    was_edited: bool = False
    notes: str = ""


class ReadingOut(BaseModel):
    id: int
    unit_id: str
    reading_date: date
    captured_at: datetime
    raw_digits: str
    predicted_raw_digits: str
    integer_m3: int
    full_value_m3: float
    delta_m3: int | None = None
    detector_confidence: float | None = None
    min_int_confidence: float | None = None
    min_dec_confidence: float | None = None
    validation_status: ValidationStatus
    was_edited: bool
    raw_image_url: str | None = None
    crop_image_url: str | None = None
    notes: str = ""
    was_overwritten: bool = False
