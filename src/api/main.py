"""FastAPI backend serving the PT-BR Water Meter Reader web app, ONNX inference, SQLite upsert, and CSV export."""

from __future__ import annotations

import base64
import csv
import io
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from src.api.database import (
    Reading,
    create_db_engine,
    get_previous_reading,
    get_same_day_reading,
    get_unit,
    get_unit_avg_weekly_m3,
    init_db,
    list_readings_with_delta,
    list_units_with_latest,
    upsert_reading,
)
from src.api.schemas import PredictResponse, ReadingCreate, ReadingOut, UnitOut
from src.api.validator import ValidationConfig, ValidationStatus, validate_reading
from src.config import PROJECT_ROOT, load_yaml_config
from src.cv.detector import OdometerDetector
from src.cv.pipeline import MeterReaderPipeline
from src.cv.recognizer import DigitRecognizer

_SAFE_TEMP_ID = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

STATUS_LABELS_PT = {
    ValidationStatus.OK.value: "OK",
    ValidationStatus.NO_DETECTION.value: "Não Detectado",
    ValidationStatus.LOW_CONFIDENCE.value: "Baixa Confiança",
    ValidationStatus.ROLLOVER_DETECTED.value: "Virada Detectada",
    ValidationStatus.ANOMALY_DECREASE.value: "Leitura Menor",
    ValidationStatus.ANOMALY_SPIKE.value: "Pico de Consumo",
}


def decode_uploaded_image_bgr(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes honoring EXIF smartphone orientation into BGR numpy array."""
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.asarray(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Arquivo de imagem inválido ou corrompido.")
        return img


def encode_crop_base64(crop_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _resolve_project_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _to_reading_out(
    row: Reading,
    delta_m3: int | None = None,
    was_overwritten: bool = False,
) -> ReadingOut:
    return ReadingOut(
        id=row.id,
        unit_id=row.unit_id,
        reading_date=row.reading_date,
        captured_at=row.captured_at,
        raw_digits=row.raw_digits,
        predicted_raw_digits=row.predicted_raw_digits,
        integer_m3=row.integer_m3,
        full_value_m3=row.full_value_m3,
        delta_m3=delta_m3,
        detector_confidence=row.detector_confidence,
        min_int_confidence=row.min_int_confidence,
        min_dec_confidence=row.min_dec_confidence,
        validation_status=ValidationStatus(row.validation_status),
        was_edited=row.was_edited,
        raw_image_url=f"/captures/{row.raw_image_path}" if row.raw_image_path else None,
        crop_image_url=f"/captures/{row.crop_image_path}" if row.crop_image_path else None,
        notes=row.notes,
        was_overwritten=was_overwritten,
    )


class PipelineRegistry:
    """Lazy-loading cache of ONNX/PyTorch MeterReaderPipeline instances (PARSeq & CRNN)."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings
        self._detector: OdometerDetector | None = None
        self._pipelines: dict[tuple[str, bool], MeterReaderPipeline] = {}

    def available_models(self) -> dict[str, bool]:
        models_cfg = self.settings.get("models", {})
        det = _resolve_project_path(models_cfg.get("detector_path", "models/detector_obb.onnx"))
        parseq = _resolve_project_path(models_cfg.get("recognizer_path", "models/recognizer_parseq.onnx"))
        crnn = PROJECT_ROOT / "models/recognizer_crnn.onnx"
        return {
            "detector_obb": det.exists(),
            "parseq_onnx": parseq.exists(),
            "crnn_onnx": crnn.exists(),
        }

    def get(self, recognizer_name: str = "parseq", use_clahe: bool = True) -> MeterReaderPipeline:
        key = (recognizer_name, use_clahe)
        if key in self._pipelines:
            return self._pipelines[key]

        models_cfg = self.settings.get("models", {})
        q_cfg = self.settings.get("quality_gate", {})

        if self._detector is None:
            det_path = _resolve_project_path(models_cfg.get("detector_path", "models/detector_obb.onnx"))
            if not det_path.exists():
                det_pt = PROJECT_ROOT / "models/detector_obb.pt"
                if det_pt.exists():
                    det_path = det_pt
                else:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Modelo detector não encontrado em {det_path}. Execute a Fase 2 primeiro.",
                    )
            self._detector = OdometerDetector(
                model_path=det_path,
                imgsz=int(models_cfg.get("detector_imgsz", 800)),
                conf_threshold=float(models_cfg.get("detector_conf_threshold", 0.35)),
                enable_center_zoom_retry=True,
            )

        if recognizer_name == "crnn":
            rec_path = PROJECT_ROOT / "models/recognizer_crnn.onnx"
            if not rec_path.exists():
                raise HTTPException(status_code=503, detail="Modelo CRNN ONNX não encontrado.")
            recognizer = DigitRecognizer(
                backend="crnn_onnx",
                model_path=rec_path,
                dual_orientation_check=bool(models_cfg.get("dual_orientation_check", True)),
                red_on_right_bonus=float(models_cfg.get("red_on_right_bonus", 0.10)),
            )
        else:
            rec_path = _resolve_project_path(
                models_cfg.get("recognizer_path", "models/recognizer_parseq.onnx")
            )
            if not rec_path.exists():
                raise HTTPException(status_code=503, detail="Modelo PARSeq ONNX não encontrado.")
            recognizer = DigitRecognizer(
                backend="parseq_onnx",
                model_path=rec_path,
                dual_orientation_check=bool(models_cfg.get("dual_orientation_check", True)),
                red_on_right_bonus=float(models_cfg.get("red_on_right_bonus", 0.10)),
            )

        pipeline = MeterReaderPipeline(
            detector=self._detector,
            recognizer=recognizer,
            use_clahe=use_clahe,
            min_laplacian_variance=float(q_cfg.get("min_laplacian_variance", 35.0)),
            max_glare_white_ratio=float(q_cfg.get("max_glare_white_ratio", 0.35)),
        )
        self._pipelines[key] = pipeline
        return pipeline


def create_app(
    *,
    database_url: str | None = None,
    captures_dir: Path | None = None,
    pipeline_factory: Callable[[str, bool], MeterReaderPipeline] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application (supports test injection)."""
    settings = load_yaml_config("app_settings.yaml")
    fleet_cfg = settings.get("fleet", {})
    storage_cfg = settings.get("storage", {})
    val_cfg_dict = settings.get("validation", {})

    val_config = ValidationConfig(
        min_detector_confidence=float(val_cfg_dict.get("min_detector_confidence", 0.50)),
        min_integer_confidence=float(val_cfg_dict.get("min_integer_confidence", 0.85)),
        min_decimal_confidence=float(val_cfg_dict.get("min_decimal_confidence", 0.85)),
        weekly_spike_cap_m3=int(val_cfg_dict.get("weekly_spike_cap_m3", 30)),
        spike_multiplier_vs_avg=float(val_cfg_dict.get("spike_multiplier_vs_avg", 3.0)),
        rollover_high_ratio=float(val_cfg_dict.get("rollover_high_ratio", 0.95)),
        rollover_low_ratio=float(val_cfg_dict.get("rollover_low_ratio", 0.05)),
    )

    if database_url is None:
        raw_url = str(storage_cfg.get("database_url", "sqlite:///data/water_meter.db"))
        if raw_url.startswith("sqlite:///") and not Path(raw_url.removeprefix("sqlite:///")).is_absolute():
            rel = raw_url.removeprefix("sqlite:///")
            database_url = f"sqlite:///{(PROJECT_ROOT / rel).as_posix()}"
        else:
            database_url = raw_url

    cap_dir = captures_dir or _resolve_project_path(storage_cfg.get("captures_dir", "data/captures"))
    tmp_dir = cap_dir / "_tmp"
    cap_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    engine = create_db_engine(database_url)
    session_factory = init_db(
        engine,
        unit_count=int(fleet_cfg.get("unit_count", 31)),
        default_integer_digits=int(fleet_cfg.get("default_integer_digits", 4)),
        default_decimal_digits=int(fleet_cfg.get("default_decimal_digits", 2)),
    )
    registry = PipelineRegistry(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cap_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        yield
        engine.dispose()

    app = FastAPI(
        title=str(settings.get("app", {}).get("title", "Leitor de Hidrômetros — Condomínio Laguna & Mare")),
        version="0.1.0",
        lifespan=lifespan,
    )

    web_dir = PROJECT_ROOT / "src" / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": registry.available_models(),
        }

    @app.get("/api/v1/units", response_model=list[UnitOut])
    def api_list_units(
        reading_date: date | None = Query(default=None, description="Reference date for read_on_date badge"),
    ) -> list[UnitOut]:
        ref_date = reading_date or date.today()
        with session_factory() as session:
            rows = list_units_with_latest(session, reference_date=ref_date)
        return [UnitOut(**r) for r in rows]

    @app.post("/api/v1/readings/predict", response_model=PredictResponse)
    async def api_predict_reading(
        unit_id: str = Form(...),
        reading_date: date = Form(...),
        image: UploadFile = File(...),
        recognizer: str = Form("parseq"),
        use_clahe: bool = Form(True),
    ) -> PredictResponse:
        unit_key = unit_id.strip().zfill(2) if unit_id.strip().isdigit() else unit_id.strip()
        rec_choice = recognizer.strip().lower()
        if rec_choice not in ("parseq", "crnn"):
            rec_choice = "parseq"

        with session_factory() as session:
            unit = get_unit(session, unit_key)
            if unit is None:
                raise HTTPException(status_code=404, detail=f"Unidade '{unit_key}' não encontrada.")
            prev = get_previous_reading(session, unit_key, reading_date)
            same_day = get_same_day_reading(session, unit_key, reading_date)
            avg_weekly = get_unit_avg_weekly_m3(session, unit_key, reading_date)

        raw_bytes = await image.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Imagem vazia.")
        img_bgr = decode_uploaded_image_bgr(raw_bytes)

        pipeline = (
            pipeline_factory(rec_choice, use_clahe)
            if pipeline_factory is not None
            else registry.get(rec_choice, use_clahe=use_clahe)
        )

        t0 = time.perf_counter()
        out = pipeline.predict(
            img_bgr,
            integer_digits=unit.integer_digits,
            decimal_digits=unit.decimal_digits,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        temp_id = f"tmp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        cv2.imwrite(str(tmp_dir / f"{temp_id}_raw.jpg"), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

        crop_b64: str | None = None
        if out.crop_bgr is not None:
            cv2.imwrite(str(tmp_dir / f"{temp_id}_crop.jpg"), out.crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            crop_b64 = encode_crop_base64(out.crop_bgr)

        validation = validate_reading(
            detected=out.detected,
            detector_confidence=out.detection.confidence if out.detection else None,
            integer_m3=out.split.integer_m3 if out.split else None,
            length_matched=out.split.length_matched if out.split else False,
            char_confidences=out.recognition.char_confidences if out.recognition else [],
            integer_digits=unit.integer_digits,
            previous_integer_m3=prev.integer_m3 if prev else None,
            previous_date=prev.reading_date if prev else None,
            current_date=reading_date,
            unit_avg_weekly_m3=avg_weekly,
            is_blurry=out.quality.is_blurry if out.quality else False,
            has_heavy_glare=out.quality.has_heavy_glare if out.quality else False,
            config=val_config,
        )

        return PredictResponse(
            temp_image_id=temp_id,
            unit_id=unit.id,
            reading_date=reading_date,
            recognizer_used=rec_choice,
            detected=out.detected,
            used_center_zoom=out.detection.used_center_zoom if out.detection else False,
            detector_confidence=round(out.detection.confidence, 4) if out.detection else None,
            orientation_degrees=out.recognition.orientation_degrees if out.recognition else None,
            raw_digits=out.split.raw_digits if out.split else "",
            integer_str=out.split.integer_str if out.split else "",
            decimal_str=out.split.decimal_str if out.split else "",
            integer_m3=out.split.integer_m3 if out.split else None,
            full_value_m3=out.split.full_value_m3 if out.split else None,
            char_confidences=[round(c, 4) for c in (out.recognition.char_confidences if out.recognition else [])],
            min_int_confidence=round(validation.min_int_confidence, 4)
            if validation.min_int_confidence is not None
            else None,
            min_dec_confidence=round(validation.min_dec_confidence, 4)
            if validation.min_dec_confidence is not None
            else None,
            previous_integer_m3=prev.integer_m3 if prev else None,
            previous_reading_date=prev.reading_date if prev else None,
            delta_m3=validation.delta_m3,
            validation_status=validation.status,
            warnings=validation.warnings,
            info_notes=validation.info_notes,
            will_overwrite_same_day=same_day is not None,
            crop_preview_base64=crop_b64,
            latency_ms=latency_ms,
        )

    @app.post("/api/v1/readings", response_model=ReadingOut)
    def api_save_reading(payload: ReadingCreate) -> ReadingOut:
        unit_key = payload.unit_id.strip().zfill(2) if payload.unit_id.strip().isdigit() else payload.unit_id.strip()

        raw_rel: str | None = None
        crop_rel: str | None = None
        if payload.temp_image_id:
            if not _SAFE_TEMP_ID.match(payload.temp_image_id):
                raise HTTPException(status_code=400, detail="Identificador de imagem temporária inválido.")
            unit_dir = cap_dir / unit_key
            unit_dir.mkdir(parents=True, exist_ok=True)
            date_tag = payload.reading_date.isoformat()

            tmp_raw = tmp_dir / f"{payload.temp_image_id}_raw.jpg"
            tmp_crop = tmp_dir / f"{payload.temp_image_id}_crop.jpg"
            if tmp_raw.exists():
                dst_raw = unit_dir / f"{date_tag}_raw.jpg"
                shutil.move(str(tmp_raw), str(dst_raw))
                raw_rel = f"{unit_key}/{date_tag}_raw.jpg"
            if tmp_crop.exists():
                dst_crop = unit_dir / f"{date_tag}_crop.jpg"
                shutil.move(str(tmp_crop), str(dst_crop))
                crop_rel = f"{unit_key}/{date_tag}_crop.jpg"

        with session_factory() as session:
            if get_unit(session, unit_key) is None:
                raise HTTPException(status_code=404, detail=f"Unidade '{unit_key}' não encontrada.")

            prev = get_previous_reading(session, unit_key, payload.reading_date)
            existing = get_same_day_reading(session, unit_key, payload.reading_date)

            values: dict[str, Any] = {
                "unit_id": unit_key,
                "reading_date": payload.reading_date,
                "raw_digits": payload.raw_digits,
                "predicted_raw_digits": payload.predicted_raw_digits,
                "integer_m3": payload.integer_m3,
                "full_value_m3": payload.full_value_m3,
                "detector_confidence": payload.detector_confidence,
                "min_int_confidence": payload.min_int_confidence,
                "min_dec_confidence": payload.min_dec_confidence,
                "validation_status": payload.validation_status.value,
                "was_edited": payload.was_edited,
                "raw_image_path": raw_rel if raw_rel is not None else (existing.raw_image_path if existing else None),
                "crop_image_path": crop_rel if crop_rel is not None else (existing.crop_image_path if existing else None),
                "notes": payload.notes.strip(),
            }
            saved, was_overwritten = upsert_reading(session, values)
            delta = (saved.integer_m3 - prev.integer_m3) if prev is not None else None
            return _to_reading_out(saved, delta_m3=delta, was_overwritten=was_overwritten)

    @app.get("/api/v1/readings", response_model=list[ReadingOut])
    def api_list_readings(
        unit_id: str | None = Query(default=None),
        start_date: date | None = Query(default=None),
        end_date: date | None = Query(default=None),
    ) -> list[ReadingOut]:
        unit_key = (
            unit_id.strip().zfill(2)
            if unit_id and unit_id.strip().isdigit()
            else (unit_id.strip() if unit_id else None)
        )
        with session_factory() as session:
            pairs = list_readings_with_delta(
                session, unit_id=unit_key, start_date=start_date, end_date=end_date
            )
        return [_to_reading_out(row, delta_m3=delta) for row, delta in pairs]

    @app.delete("/api/v1/readings/{reading_id}")
    def api_delete_reading(reading_id: int) -> dict[str, Any]:
        with session_factory() as session:
            row = session.get(Reading, reading_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Leitura não encontrada.")
            session.delete(row)
            session.commit()
        return {"deleted": True, "id": reading_id}

    @app.get("/api/v1/readings/export.csv")
    def api_export_csv(
        unit_id: str | None = Query(default=None),
        start_date: date | None = Query(default=None),
        end_date: date | None = Query(default=None),
    ) -> Response:
        unit_key = (
            unit_id.strip().zfill(2)
            if unit_id and unit_id.strip().isdigit()
            else (unit_id.strip() if unit_id else None)
        )
        with session_factory() as session:
            pairs = list_readings_with_delta(
                session, unit_id=unit_key, start_date=start_date, end_date=end_date
            )

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Unidade",
                "Data",
                "Leitura (m³)",
                "Leitura Completa (m³)",
                "Consumo vs Anterior (m³)",
                "Status",
                "Confiança Inteiro",
                "Editado",
                "OBS",
            ]
        )
        for row, delta in pairs:
            conf_str = f"{row.min_int_confidence:.1%}" if row.min_int_confidence is not None else ""
            writer.writerow(
                [
                    row.unit_id,
                    row.reading_date.strftime("%d/%m/%Y"),
                    f"{row.integer_m3:04d}",
                    f"{row.full_value_m3:.2f}",
                    "" if delta is None else str(delta),
                    STATUS_LABELS_PT.get(row.validation_status, row.validation_status),
                    conf_str,
                    "Sim" if row.was_edited else "Não",
                    row.notes,
                ]
            )

        # UTF-8 with BOM so Brazilian Microsoft Excel displays accents (m³, Confiança, Não) cleanly
        csv_bytes = buf.getvalue().encode("utf-8-sig")
        filename = f"leituras_agua_{date.today().isoformat()}.csv"
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/captures/{file_path:path}", include_in_schema=False)
    def serve_capture(file_path: str) -> FileResponse:
        target = (cap_dir / file_path).resolve()
        if not str(target).startswith(str(cap_dir.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail="Imagem não encontrada.")
        return FileResponse(target)

    return app


app = create_app()
