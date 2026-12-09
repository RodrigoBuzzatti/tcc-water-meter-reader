# TCC Water Meter Reader

#### Student: [Rodrigo Buzzatti](https://github.com/RodrigoBuzzatti)
#### Supervisor: Manoela Kohler (https://github.com/link_do_github)

---

Trabalho apresentado ao curso [VC MASTER](https://ica.puc-rio.ai/vc-master) como pré-requisito para conclusão de curso e obtenção de crédito na disciplina "Projetos de Sistemas Inteligentes de Apoio à Decisão".

- [Code Link](https://github.com/RodrigoBuzzatti/tcc-water-meter-reader)

---

### Abstract

Many condominiums in Brazil have individual water meters (one per house), while the water utility provider sends a single consolidated bill to the condominium. It is up to the condominium administration to prorate the bill per house based on each unit's individual consumption.

Today, this measurement process is typically performed manually on paper spreadsheets like the one below:

- Because readings must be collected weekly across 31 houses, the manual workflow is time-consuming and prone to transcription errors.
- This project automates water meter reading using Computer Vision techniques, from capturing a photo to validating and exporting structured consumption records.

![Spreadsheet with weekly water consumption](./images/image.png "Spreadsheet with water consumption per week")

The automated pipeline locates the mechanical counter window and recognizes its rolling digits via Computer Vision:

![Sample Brazilian water meter](./images/image-1.png "Sample of a water meter")

*Sample of a mechanical water meter*

![Water meter digit bounding boxes](./images/image-2.png "Sample of digit recognition on a water meter")

*Sample of a water meter and digit localization*

---

### 1. Introduction & System Architecture

To automate weekly meter reading for a 31-house condominium (*Condomínio Laguna & Mare*, where all units share a uniform **4 black integer + 2 red decimal = 6-digit** meter format), this project implements a lightweight local web application in **Portuguese (PT-BR)** backed by a **Python / FastAPI** service and a multi-stage **PyTorch / ONNX** Computer Vision pipeline.

An operator selects the house number (`01`–`31`), captures a photo with a laptop webcam (or uploads / takes a photo from a mobile browser), reviews the cropped odometer and AI-extracted reading, and confirms it to store the tuple `(Unidade, Data, Leitura em m³)` in SQLite (one upserted reading per unit per calendar day) with one-click CSV export.

#### 1.1 High-Level Architecture

```mermaid
flowchart LR
    subgraph Client["Web UI - PT-BR (HTML5 / CSS / Vanilla JS)"]
        UI1["Aba Captura (Unidade 01-31 + Webcam / Foto)"]
        UI2["Revisao (Recorte + Digitos + Alertas)"]
        UI3["Historico + Exportacao CSV"]
    end

    subgraph Server["FastAPI Backend (Python 3.11)"]
        API1["POST /api/v1/readings/predict"]
        API2["POST /api/v1/readings (Upsert Unidade + Data)"]
        API3["GET /api/v1/readings & /export.csv"]
        VAL["Billing-Aware Temporal Validator"]
    end

    subgraph CV["Computer Vision Pipeline (PyTorch / ONNX Runtime)"]
        S1["1. YOLO11n-obb Detector (360-deg + High-Res)"]
        S2["2. Full-Res Perspective Warp + LAB-CLAHE + Quality Gate"]
        S3["3. Dual 0/180-deg Upright Resolver + PARSeq (0-9)"]
        S4["4. Integer / Decimal Splitter (4+2 / 5+3)"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph Store["Local Persistence"]
        DB[("SQLite (water_meter.db)")]
        FS["data/captures/ (raw + crop JPGs)"]
    end

    UI1 --> API1
    API1 --> S1
    S4 --> VAL
    VAL --> UI2
    UI2 --> API2
    API2 --> DB
    API2 --> FS
    UI3 --> API3
    API3 --> DB
```

#### 1.2 Computer Vision Pipeline

1. **Stage 1 — Full-360° Odometer Detection (`YOLO11n-obb`):** Detects the oriented bounding box (OBB) of the mechanical counter window while ignoring nearby distractors (serial numbers, barcodes, leaves, mud, and gravel in buried ground boxes). Trained with full 360° rotation (`degrees=180.0`) and zoom-out/clutter augmentation so sideways (`90°`/`270°`), upside-down (`180°`), and small buried meters are detected reliably.
2. **Stage 2 — Full-Resolution Perspective Warp, Glare Recovery & Quality Gate:** Warps the detected polygon directly from the **original full-resolution image** into a flat horizontal strip, applies `LAB`-space **CLAHE** to pull digits out of hazy glass reflections while preserving black vs. red chroma, and computes blur/glare diagnostics.
3. **Stage 3 — Deterministic `0°`/`180°` Upright Resolver & End-to-End STR (`PARSeq` / `CRNN`):** Evaluates both `0°` and `180°` horizontal candidates using a dual signal — **red-on-right spatial hue cue** plus **STR sequence confidence** (vocabulary constrained to digits `0–9`) — resolving arbitrary camera rotation without manual character slicing.
4. **Stage 4 — Integer vs. Decimal Splitting:** Uses unit meter configuration (`4` integer `m³` + `2` red decimal digits for the 31 condominium houses; `5 + 3` for IEEE DataPort evaluation).
5. **Stage 5 — Billing-Aware Post-Processing & Temporal Validation:**
   - **Integer-First Confidence Gate:** Gates `LOW_CONFIDENCE` alerts strictly on the 4 billable integer `m³` digits (`min_int_conf < 0.85`), surfacing only an informational note when a fast-spinning rightmost red decimal digit is half-rolled.
   - **Monotonicity & Rollover Filter:** Flags `ANOMALY_DECREASE` if $R_{\text{curr}} < R_{\text{prev}}$ (while recognizing counter rollover near `9999 → 0000` as `ROLLOVER_DETECTED` and allowing explicit overrides with an `OBS` note for physical meter replacements).
   - **Consumption Spike Check:** Flags `ANOMALY_SPIKE` when weekly consumption exceeds expected bounds (catching OCR errors or real water leaks).

---

### 2. Modeling & Experimental Setup

#### 2.1 Datasets

1. **IEEE DataPort Water Meter Dataset** ([DOI: 10.21227/tdqj-cw20](https://ieee-dataport.org/open-access/water-meter-dataset), Roman Kucev / Yandex.Toloka, CC BY):
   - **1,244 images** with binary odometer segmentation masks and ground-truth reading strings encoded in filenames (`<water_meter_id>_<reading>`), predominantly `5+3` (8-digit) meters.
   - Split **grouped by `water_meter_id`** (`70%` train / `15%` val / `15%` test) to prevent physical-meter leakage.
   - Segmentation masks are converted automatically to normalized 4-corner YOLO-OBB labels via `cv2.minAreaRect`.
2. **Real-World Condominium Dataset (*Condomínio Laguna & Mare*, ~96 photos):**
   - Uniform `4+2` (6-digit) Brazilian meters captured in real outdoor ground-box conditions (glare, dirt, leaves, arbitrary `0°`/`90°`/`180°`/`270°` angles), using the same `<unit_id>_<6-digit-reading>[_<seq>].jpg` filename convention.
   - Split **grouped by Unit ID**: **20 units (~60 photos)** for domain adaptation + **11 unseen units (~36 photos)** strictly held out for out-of-domain evaluation.

#### 2.2 Tech Stack & Hardware

- **Environment:** Python 3.11 (`venv` + `pip`), PyTorch (CUDA 12.x), Ultralytics (`YOLO11n-obb`), `PARSeq`, `CRNN` (CNN + BiLSTM + CTC), OpenCV, Albumentations, ONNX Runtime.
- **Web Application:** FastAPI + Uvicorn + SQLite + lightweight HTML/CSS/Vanilla JS (Portuguese UI, laptop webcam + mobile camera upload fallback, UTF-8 CSV export).
- **Training Hardware:** Local **NVIDIA GeForce GTX 1650 (4 GB VRAM)**; production inference exported to **ONNX Runtime (CPU)** for fast laptop execution.

#### 2.3 Planned Experimental Matrix

| Exp | Pipeline Configuration | Evaluation Sets | Goal |
| :---: | :--- | :--- | :--- |
| **E1** | `YOLO11n-obb` (IEEE) + Pre-trained `PARSeq` (Zero-Shot) | IEEE Test + Condo Test | Off-the-shelf STR baseline |
| **E2** | `YOLO11n-obb` (IEEE) + Fine-tuned `CRNN` (IEEE → +Condo) | IEEE Test + Condo Test | Classic lightweight STR baseline (`CNN + BiLSTM + CTC`) |
| **E3** | `YOLO11n-obb` (IEEE) + Fine-tuned `PARSeq` (IEEE only) | IEEE Test + Condo Test | Quantify fine-tuning gain & Russian→Brazilian domain gap |
| **E4** | Domain-Adapted `YOLO11n-obb` (`360°` + Clutter) + `PARSeq` (IEEE + 20 Condo Units) | Condo Test (11 Unseen Units + `90°`/`180°` stress test) | Production accuracy on unseen buried/glared/rotated meters |
| **E5** | Hard-Case & Validator Ablation (LAB-CLAHE + Glare/Dirt Augs + Temporal Gates) | Hard Condo subset + weekly rounds | Measure glare recovery, `0°`/`180°` resolver & validator catch rate |
| **E6** | Inference Benchmark (PyTorch GTX 1650 vs. PyTorch CPU vs. ONNX Runtime CPU) | 100 test images | Latency (`ms/image`) & deployability on standard laptop |

#### 2.4 Quickstart (Local Development on Windows)

```powershell
# 1. Create and activate Python virtual environment (Python 3.11+ recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA 12.4 (for NVIDIA GTX 1650)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install project dependencies
pip install -r requirements.txt

# 4. Verify GPU & environment
python scripts/check_gpu.py

# 5. Run unit tests
pytest

# 6. Launch the Portuguese Web App locally (http://localhost:8000)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Place your raw datasets in:
- `data/raw/ieee_dataport/` (IEEE DataPort 1,244 images + masks)
- `data/raw/condo/` (condominium photos named `<unit_id>_<6-digit-reading>[_<seq>].jpg`)

---

### 3. Results

Pending (Experiments E1–E6, confusion/error analysis on glared and half-rolled digits, and web app screenshots).

---

### 4. Conclusions

Pending.

---

Registration: 242.100.284

Pontifícia Universidade Católica do Rio de Janeiro

Post Graduation Course *Visão Computacional Master*
