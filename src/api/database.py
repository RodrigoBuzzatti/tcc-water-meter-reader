"""SQLite ORM models, initialization, 31-unit auto-seed, and same-day upsert helpers."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    desc,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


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
    unit_id: Mapped[str] = mapped_column(String(8), ForeignKey("units.id"), nullable=False, index=True)
    reading_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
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


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine for SQLite, ensuring parent directories exist."""
    if database_url.startswith("sqlite:///"):
        db_file = Path(database_url.removeprefix("sqlite:///"))
        if str(db_file) != ":memory:":
            db_file.parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


def init_db(
    engine: Engine,
    unit_count: int = 31,
    default_integer_digits: int = 4,
    default_decimal_digits: int = 2,
) -> sessionmaker[Session]:
    """Create tables and idempotently seed Units `01` through `unit_count`."""
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    with factory() as session:
        existing_ids = set(session.scalars(select(Unit.id)).all())
        new_units = [
            Unit(
                id=f"{i:02d}",
                label=f"Casa {i:02d}",
                integer_digits=default_integer_digits,
                decimal_digits=default_decimal_digits,
            )
            for i in range(1, unit_count + 1)
            if f"{i:02d}" not in existing_ids
        ]
        if new_units:
            session.add_all(new_units)
            session.commit()

    return factory


def get_unit(session: Session, unit_id: str) -> Unit | None:
    return session.get(Unit, unit_id)


def get_previous_reading(session: Session, unit_id: str, before_date: date) -> Reading | None:
    """Return the most recent reading for `unit_id` strictly prior to `before_date`."""
    stmt = (
        select(Reading)
        .where(Reading.unit_id == unit_id, Reading.reading_date < before_date)
        .order_by(desc(Reading.reading_date))
        .limit(1)
    )
    return session.scalars(stmt).first()


def get_same_day_reading(session: Session, unit_id: str, reading_date: date) -> Reading | None:
    stmt = select(Reading).where(
        Reading.unit_id == unit_id,
        Reading.reading_date == reading_date,
    )
    return session.scalars(stmt).first()


def get_unit_avg_weekly_m3(session: Session, unit_id: str, before_date: date) -> float | None:
    """Compute average weekly positive consumption (m3/week) across prior readings of a unit."""
    stmt = (
        select(Reading)
        .where(Reading.unit_id == unit_id, Reading.reading_date < before_date)
        .order_by(Reading.reading_date.asc())
    )
    rows = list(session.scalars(stmt).all())
    if len(rows) < 2:
        return None

    weekly_rates: list[float] = []
    for prev, curr in zip(rows, rows[1:]):
        delta = curr.integer_m3 - prev.integer_m3
        days = (curr.reading_date - prev.reading_date).days
        if delta >= 0 and days > 0:
            weekly_rates.append(delta / (days / 7.0))

    if not weekly_rates:
        return None
    return float(sum(weekly_rates) / len(weekly_rates))


def upsert_reading(session: Session, values: dict[str, Any]) -> tuple[Reading, bool]:
    """Insert or overwrite the reading for `(unit_id, reading_date)`. Returns `(reading, was_overwritten)`."""
    existing = get_same_day_reading(session, values["unit_id"], values["reading_date"])
    now = datetime.now()

    if existing is not None:
        for key, val in values.items():
            if key not in ("id", "unit_id", "reading_date"):
                setattr(existing, key, val)
        existing.captured_at = now
        session.commit()
        session.refresh(existing)
        return existing, True

    row = Reading(**values, captured_at=now)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row, False


def list_units_with_latest(session: Session, reference_date: date | None = None) -> list[dict[str, Any]]:
    """Return all units ordered by ID along with their latest reading and whether read on `reference_date`."""
    units = list(session.scalars(select(Unit).order_by(Unit.id.asc())).all())
    readings = list(
        session.scalars(select(Reading).order_by(Reading.unit_id.asc(), desc(Reading.reading_date))).all()
    )
    latest_by_unit: dict[str, Reading] = {}
    read_on_ref: set[str] = set()
    for r in readings:
        if r.unit_id not in latest_by_unit:
            latest_by_unit[r.unit_id] = r
        if reference_date is not None and r.reading_date == reference_date:
            read_on_ref.add(r.unit_id)

    result: list[dict[str, Any]] = []
    for u in units:
        last = latest_by_unit.get(u.id)
        result.append(
            {
                "id": u.id,
                "label": u.label,
                "integer_digits": u.integer_digits,
                "decimal_digits": u.decimal_digits,
                "last_integer_m3": last.integer_m3 if last else None,
                "last_reading_date": last.reading_date if last else None,
                "read_on_date": u.id in read_on_ref,
            }
        )
    return result


def list_readings_with_delta(
    session: Session,
    unit_id: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[tuple[Reading, int | None]]:
    """Return readings matching optional filters paired with consumption delta vs. prior reading."""
    all_stmt = select(Reading).order_by(Reading.unit_id.asc(), Reading.reading_date.asc())
    if unit_id:
        all_stmt = all_stmt.where(Reading.unit_id == unit_id)
    all_rows = list(session.scalars(all_stmt).all())

    # Compute delta vs. previous reading per unit
    delta_by_id: dict[int, int | None] = {}
    prev_by_unit: dict[str, Reading] = {}
    for row in all_rows:
        prev = prev_by_unit.get(row.unit_id)
        delta_by_id[row.id] = (row.integer_m3 - prev.integer_m3) if prev is not None else None
        prev_by_unit[row.unit_id] = row

    filtered = [
        row
        for row in all_rows
        if (start_date is None or row.reading_date >= start_date)
        and (end_date is None or row.reading_date <= end_date)
    ]
    # Most recent date first, then unit 01..31
    filtered.sort(key=lambda r: (-r.reading_date.toordinal(), r.unit_id))
    return [(row, delta_by_id[row.id]) for row in filtered]
