"""Evaluate Experiments E1 (Zero-Shot PARSeq), E2 (CRNN), E3 (Fine-Tuned PARSeq), E5 (CLAHE), and E6 (Latency)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.cv.data_prep import parse_condo_filename
from src.cv.detector import OdometerDetector
from src.cv.metrics import evaluate_predictions
from src.cv.pipeline import MeterReaderPipeline
from src.cv.recognizer import DigitRecognizer
from src.cv.rectifier import apply_lab_clahe


def eval_on_ieee_crops(
    recognizer: DigitRecognizer,
    df_test: pd.DataFrame,
    crops_dir: Path,
    use_clahe: bool = True,
) -> tuple[dict[str, float], float]:
    preds: list[str] = []
    targets: list[str] = []
    int_lens: list[int] = []
    latencies_ms: list[float] = []

    for _, row in df_test.iterrows():
        p = crops_dir / "images" / row["split"] / row["filename"]
        img = cv2.imread(str(p))
        if use_clahe:
            img = apply_lab_clahe(img)
        t0 = time.perf_counter()
        res = recognizer.recognize(img)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(res.raw_digits)
        targets.append(str(row["reading_digits"]))
        int_lens.append(int(row["integer_digits"]))

    metrics = evaluate_predictions(preds, targets, int_lens)
    return metrics, float(np.mean(latencies_ms)) if latencies_ms else 0.0


def eval_on_condo_crops(
    recognizer: DigitRecognizer,
    condo_crops_dir: Path,
    use_clahe: bool = True,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    suffix = "_clahe.jpg" if use_clahe else "_raw.jpg"
    crop_files = sorted(condo_crops_dir.glob(f"*{suffix}"))
    preds: list[str] = []
    targets: list[str] = []
    int_lens: list[int] = []
    details: list[dict[str, Any]] = []

    for cp in crop_files:
        orig_stem = cp.name[: -len(suffix)]
        parsed = parse_condo_filename(f"{orig_stem}.JPEG")
        img = cv2.imread(str(cp))
        res = recognizer.recognize(img)
        preds.append(res.raw_digits)
        targets.append(parsed.reading_digits)
        int_lens.append(parsed.integer_digits)
        details.append(
            {
                "unit": parsed.meter_id,
                "gt_full": parsed.reading_digits,
                "gt_int": parsed.integer_str,
                "pred_full": res.raw_digits,
                "pred_int": res.raw_digits[: parsed.integer_digits],
                "int_match": res.raw_digits[: parsed.integer_digits] == parsed.integer_str,
                "full_match": res.raw_digits == parsed.reading_digits,
                "orientation": res.orientation_degrees,
                "min_int_conf": round(min(res.char_confidences[: parsed.integer_digits]), 3)
                if len(res.char_confidences) >= parsed.integer_digits
                else 0.0,
            }
        )

    return evaluate_predictions(preds, targets, int_lens), details


def eval_end_to_end_latency(
    detector_path: Path,
    recognizer: DigitRecognizer,
    df_test: pd.DataFrame,
    obb_images_dir: Path,
    n_images: int = 30,
) -> dict[str, float]:
    detector = OdometerDetector(model_path=detector_path, imgsz=800, conf_threshold=0.35)
    pipeline = MeterReaderPipeline(detector=detector, recognizer=recognizer, use_clahe=True)

    times_ms: list[float] = []
    preds: list[str] = []
    targets: list[str] = []
    int_lens: list[int] = []
    detected = 0

    for _, row in df_test.head(n_images).iterrows():
        img = cv2.imread(str(obb_images_dir / row["filename"]))
        t0 = time.perf_counter()
        out = pipeline.predict(
            img,
            integer_digits=int(row["integer_digits"]),
            decimal_digits=int(row["decimal_digits"]),
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if out.detected and out.recognition is not None:
            detected += 1
            preds.append(out.recognition.raw_digits)
        else:
            preds.append("")
        targets.append(str(row["reading_digits"]))
        int_lens.append(int(row["integer_digits"]))

    m = evaluate_predictions(preds, targets, int_lens)
    m["detection_rate"] = detected / max(1, len(targets))
    m["avg_latency_ms"] = float(np.mean(times_ms)) if times_ms else 0.0
    return m


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 evaluation suite (E1, E2, E3, E5, E6).")
    parser.add_argument("--only", choices=["all", "e1"], default="all")
    parser.add_argument("--e2e-count", type=int, default=30)
    args = parser.parse_args()

    crops_dir = PROJECT_ROOT / "data/processed/crops_dataset"
    condo_crops_dir = PROJECT_ROOT / "data/processed/condo_obb/crops"
    obb_test_dir = PROJECT_ROOT / "data/processed/obb_dataset/images/test"
    models_dir = PROJECT_ROOT / "models"

    df = pd.read_csv(crops_dir / "manifest.csv", dtype={"reading_digits": str})
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    summary: dict[str, Any] = {}

    experiments: list[tuple[str, DigitRecognizer, bool]] = [
        (
            "E1_zero_shot_parseq_clahe",
            DigitRecognizer(backend="parseq_pt", model_path=None, device="cpu", dual_orientation_check=True),
            True,
        ),
        (
            "E1_zero_shot_parseq_raw",
            DigitRecognizer(backend="parseq_pt", model_path=None, device="cpu", dual_orientation_check=True),
            False,
        ),
    ]

    if args.only == "all":
        crnn_onnx = models_dir / "recognizer_crnn.onnx"
        parseq_onnx = models_dir / "recognizer_parseq.onnx"
        parseq_pt = models_dir / "recognizer_parseq.pt"

        if crnn_onnx.exists():
            experiments.append(
                (
                    "E2_crnn_onnx_clahe",
                    DigitRecognizer(backend="crnn_onnx", model_path=crnn_onnx, dual_orientation_check=True),
                    True,
                )
            )
        if parseq_onnx.exists():
            experiments.append(
                (
                    "E3_parseq_onnx_clahe",
                    DigitRecognizer(backend="parseq_onnx", model_path=parseq_onnx, dual_orientation_check=True),
                    True,
                )
            )
            experiments.append(
                (
                    "E5_parseq_onnx_raw_no_clahe",
                    DigitRecognizer(backend="parseq_onnx", model_path=parseq_onnx, dual_orientation_check=True),
                    False,
                )
            )
        elif parseq_pt.exists():
            experiments.append(
                (
                    "E3_parseq_pt_clahe",
                    DigitRecognizer(backend="parseq_pt", model_path=parseq_pt, device="cpu", dual_orientation_check=True),
                    True,
                )
            )

    print("=" * 76)
    print("Phase 3 Evaluation Suite (IEEE Test n=187 + 5 Detected Condo Crops)")
    print("=" * 76)

    for exp_name, rec, use_clahe in experiments:
        ieee_m, avg_ms = eval_on_ieee_crops(rec, df_test, crops_dir, use_clahe=use_clahe)
        condo_m, condo_details = eval_on_condo_crops(rec, condo_crops_dir, use_clahe=use_clahe)
        summary[exp_name] = {
            "use_clahe": use_clahe,
            "ieee_test": ieee_m,
            "ocr_avg_ms_cpu": round(avg_ms, 2),
            "condo_zero_shot": condo_m,
            "condo_details": condo_details,
        }
        print(
            f"{exp_name:<30} | IEEE int={ieee_m['integer_exact_match']:.1%} full={ieee_m['full_exact_match']:.1%} "
            f"CER={ieee_m['cer']:.4f} | Condo int={condo_m['integer_exact_match']:.1%} "
            f"full={condo_m['full_exact_match']:.1%} | {avg_ms:.1f} ms/crop"
        )
        for d in condo_details:
            mark = "OK" if d["int_match"] else "ERR"
            print(
                f"    [{mark}] {d['unit']} GT={d['gt_int']}.{d['gt_full'][4:]} "
                f"-> PRED={d['pred_full']} (rot={d['orientation']}deg, min_int_conf={d['min_int_conf']:.2f})"
            )

    # E6: End-to-End CPU ONNX Pipeline Benchmark (YOLO11n-obb ONNX + PARSeq ONNX)
    det_onnx = models_dir / "detector_obb.onnx"
    parseq_onnx = models_dir / "recognizer_parseq.onnx"
    if args.only == "all" and det_onnx.exists() and parseq_onnx.exists():
        print("-" * 76)
        e2e_rec = DigitRecognizer(backend="parseq_onnx", model_path=parseq_onnx, dual_orientation_check=True)
        e6 = eval_end_to_end_latency(det_onnx, e2e_rec, df_test, obb_test_dir, n_images=args.e2e_count)
        summary["E6_end_to_end_onnx_cpu"] = e6
        print(
            f"E6 End-to-End ONNX CPU (n={args.e2e_count}): det={e6['detection_rate']:.1%} | "
            f"int_exact={e6['integer_exact_match']:.1%} | full_exact={e6['full_exact_match']:.1%} | "
            f"CER={e6['cer']:.4f} | avg_latency={e6['avg_latency_ms']:.1f} ms/img"
        )

    out_json = PROJECT_ROOT / "data/processed/phase3_evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 76)
    print(f"Saved evaluation summary to: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
