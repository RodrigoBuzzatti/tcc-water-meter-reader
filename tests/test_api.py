"""End-to-end FastAPI tests: 31-unit seed, predict, same-day upsert, anomaly check, CSV export, and real ONNX smoke test."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import PROJECT_ROOT
from src.cv.detector import OBBDetection
from src.cv.pipeline import PipelineOutput
from src.cv.recognizer import RecognitionResult
from src.cv.rectifier import QualityMetrics
from src.cv.splitter import split_reading


def _encode_dummy_jpg() -> bytes:
    img = np.full((240, 320, 3), 200, dtype=np.uint8)
    cv2.putText(img, "012818", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _FakePipeline:
    def __init__(self, digits: str = "012818", confs: list[float] | None = None) -> None:
        self.digits = digits
        self.confs = confs or [0.98, 0.97, 0.96, 0.95, 0.92, 0.90]

    def predict(self, image_bgr: np.ndarray, integer_digits: int = 4, decimal_digits: int = 2) -> PipelineOutput:
        crop = np.full((64, 240, 3), 235, dtype=np.uint8)
        return PipelineOutput(
            detected=True,
            detection=OBBDetection(corners=[(10, 10), (200, 10), (200, 60), (10, 60)], confidence=0.94),
            quality=QualityMetrics(laplacian_variance=180.0, glare_white_ratio=0.05, is_blurry=False, has_heavy_glare=False),
            recognition=RecognitionResult(
                raw_digits=self.digits,
                char_confidences=self.confs,
                orientation_degrees=0,
                red_on_right_score=0.85,
            ),
            split=split_reading(self.digits, integer_digits=integer_digits, decimal_digits=decimal_digits),
            crop_bgr=crop,
        )


def test_full_api_workflow_upsert_validation_and_csv(tmp_path: Path) -> None:
    pipe_state = {"pipe": _FakePipeline("012818")}
    app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        captures_dir=tmp_path / "captures",
        pipeline_factory=lambda _rec, _clahe: pipe_state["pipe"],
    )

    with TestClient(app) as client:
        # 1. Index & Health & 31 seeded units
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Leitor de Hidrômetros" in r_idx.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_units = client.get("/api/v1/units?reading_date=2026-12-01")
        assert r_units.status_code == 200
        units = r_units.json()
        assert len(units) == 31
        assert units[0]["id"] == "01"
        assert units[0]["integer_digits"] == 4
        assert units[0]["decimal_digits"] == 2

        # 2. Predict for unit 03 on 2026-12-01
        jpg = _encode_dummy_jpg()
        r_pred = client.post(
            "/api/v1/readings/predict",
            data={"unit_id": "03", "reading_date": "2026-12-01", "recognizer": "parseq", "use_clahe": "true"},
            files={"image": ("meter.jpg", jpg, "image/jpeg")},
        )
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["detected"] is True
        assert pred["integer_m3"] == 128
        assert pred["full_value_m3"] == 128.18
        assert pred["validation_status"] == "OK"
        assert pred["will_overwrite_same_day"] is False
        assert pred["crop_preview_base64"].startswith("data:image/jpeg;base64,")

        # 3. Save reading & verify image endpoint
        r_save = client.post(
            "/api/v1/readings",
            json={
                "unit_id": "03",
                "reading_date": "2026-12-01",
                "temp_image_id": pred["temp_image_id"],
                "raw_digits": pred["raw_digits"],
                "predicted_raw_digits": pred["raw_digits"],
                "integer_m3": pred["integer_m3"],
                "full_value_m3": pred["full_value_m3"],
                "detector_confidence": pred["detector_confidence"],
                "min_int_confidence": pred["min_int_confidence"],
                "min_dec_confidence": pred["min_dec_confidence"],
                "validation_status": pred["validation_status"],
                "was_edited": False,
                "notes": "Leitura limpa",
            },
        )
        assert r_save.status_code == 200
        saved = r_save.json()
        assert saved["was_overwritten"] is False
        assert saved["raw_image_url"] == "/captures/03/2026-12-01_raw.jpg"
        assert client.get(saved["raw_image_url"]).status_code == 200
        assert client.get(saved["crop_image_url"]).status_code == 200

        # 4. Same-day retake -> should flag will_overwrite_same_day and upsert cleanly
        pipe_state["pipe"] = _FakePipeline("012905")
        r_pred2 = client.post(
            "/api/v1/readings/predict",
            data={"unit_id": "03", "reading_date": "2026-12-01"},
            files={"image": ("meter2.jpg", jpg, "image/jpeg")},
        )
        assert r_pred2.json()["will_overwrite_same_day"] is True
        r_save2 = client.post(
            "/api/v1/readings",
            json={
                "unit_id": "03",
                "reading_date": "2026-12-01",
                "temp_image_id": r_pred2.json()["temp_image_id"],
                "raw_digits": "012905",
                "predicted_raw_digits": "012905",
                "integer_m3": 129,
                "full_value_m3": 129.05,
                "validation_status": "OK",
                "was_edited": False,
                "notes": "Foto refeita",
            },
        )
        assert r_save2.status_code == 200
        assert r_save2.json()["was_overwritten"] is True
        assert len(client.get("/api/v1/readings").json()) == 1

        # 5. Later date with lower reading -> ANOMALY_DECREASE
        pipe_state["pipe"] = _FakePipeline("012000")
        r_dec = client.post(
            "/api/v1/readings/predict",
            data={"unit_id": "03", "reading_date": "2026-12-08"},
            files={"image": ("meter3.jpg", jpg, "image/jpeg")},
        )
        assert r_dec.status_code == 200
        assert r_dec.json()["validation_status"] == "ANOMALY_DECREASE"
        assert r_dec.json()["previous_integer_m3"] == 129
        assert r_dec.json()["delta_m3"] == -9

        # 6. UTF-8 BOM Portuguese CSV export
        r_csv = client.get("/api/v1/readings/export.csv")
        assert r_csv.status_code == 200
        assert r_csv.content.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
        csv_text = r_csv.content.decode("utf-8-sig")
        assert "Unidade,Data,Leitura (m³),Leitura Completa (m³)" in csv_text
        assert "03,01/12/2026,0129,129.05" in csv_text

        # 7. Delete reading
        rid = r_save2.json()["id"]
        assert client.delete(f"/api/v1/readings/{rid}").status_code == 200
        assert client.get("/api/v1/readings").json() == []


def test_real_onnx_end_to_end_on_condo_photo(tmp_path: Path) -> None:
    """Integration test running live detector_obb.onnx + recognizer_crnn.onnx on a real condo photo."""
    det = PROJECT_ROOT / "models/detector_obb.onnx"
    crnn = PROJECT_ROOT / "models/recognizer_crnn.onnx"
    photo = PROJECT_ROOT / "data/raw/condo/id_02_value_0122_82.JPEG"
    if not (det.exists() and crnn.exists() and photo.exists()):
        pytest.skip("Local ONNX models or sample condo photo not present.")

    app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'live.db').as_posix()}",
        captures_dir=tmp_path / "captures",
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/readings/predict",
            data={"unit_id": "02", "reading_date": "2026-12-08", "recognizer": "crnn", "use_clahe": "true"},
            files={"image": (photo.name, photo.read_bytes(), "image/jpeg")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["detected"] is True
        assert body["integer_m3"] == 122
        assert body["raw_digits"] == "012282"
        assert body["validation_status"] == "OK"
        assert body["crop_preview_base64"].startswith("data:image/jpeg;base64,")
