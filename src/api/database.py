"""SQLite ORM models (Unit, Reading with UNIQUE(unit_id, reading_date) upsert) — Phase 4."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Unit(Base):
    __tablename__ = "units"

    id: Mapped[str] = mapped_column(String(8), primary_key=True)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    integer_digits: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    decimal_digits: Mapped[int] = mapped_column(Integer, default=2, nullable=False)


class Reading(Base):
    __tablename__ = "readings"
    __table_args__ = (UniqueConstraint("unit_id", "reading_date", name="uq_unit_reading_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    unit_id: Mapped[str] = mapped_column(String(8), ForeignKey("units.id"), nullable=False)
    reading_date: Mapped[date] = mapped_column(Date, nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, nullable=False)
    raw_digits: Mapped[str] = mapped_column(String(16), nullable=False)
    predicted_raw_digits: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    integer_m3: Mapped[int] = mapped_column(Integer, nullable=False)
    full_value_m3: Mapped[float] = mapped_column(Float, nullable=False)
    detector_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_int_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_dec_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    validation_status: Mapped[str] = mapped_column(String(32), nullable=False)
    was_edited: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    raw_image_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    crop_image_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    notes: Mapped[str] = mapped_column(String(512), default="", nullable=False)
