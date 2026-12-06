"""Stage 5: Billing-aware confidence and temporal validation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class ValidationStatus(str, Enum):
    OK = "OK"
    NO_DETECTION = "NO_DETECTION"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    ROLLOVER_DETECTED = "ROLLOVER_DETECTED"
    ANOMALY_DECREASE = "ANOMALY_DECREASE"
    ANOMALY_SPIKE = "ANOMALY_SPIKE"


@dataclass(frozen=True)
class ValidationConfig:
    min_detector_confidence: float = 0.50
    min_integer_confidence: float = 0.85
    min_decimal_confidence: float = 0.85
    weekly_spike_cap_m3: int = 30
    spike_multiplier_vs_avg: float = 3.0
    rollover_high_ratio: float = 0.95
    rollover_low_ratio: float = 0.05


@dataclass(frozen=True)
class ValidationResult:
    status: ValidationStatus
    min_int_confidence: float | None
    min_dec_confidence: float | None
    delta_m3: int | None
    warnings: list[str] = field(default_factory=list)
    info_notes: list[str] = field(default_factory=list)


def validate_reading(
    *,
    detected: bool,
    detector_confidence: float | None,
    integer_m3: int | None,
    length_matched: bool,
    char_confidences: list[float],
    integer_digits: int = 4,
    previous_integer_m3: int | None = None,
    previous_date: date | None = None,
    current_date: date | None = None,
    unit_avg_weekly_m3: float | None = None,
    is_blurry: bool = False,
    has_heavy_glare: bool = False,
    config: ValidationConfig | None = None,
) -> ValidationResult:
    """Validate a predicted meter reading using integer-first confidence and temporal rules."""
    cfg = config or ValidationConfig()
    warnings: list[str] = []
    info_notes: list[str] = []

    if is_blurry or has_heavy_glare:
        warnings.append(
            "Reflexo forte ou sujeira/desfoque no visor — se necessário, mude o ângulo ou limpe o vidro."
        )

    if not detected or detector_confidence is None:
        warnings.append("Nenhum hidrômetro detectado na imagem. Tire nova foto ou digite manualmente.")
        return ValidationResult(
            status=ValidationStatus.NO_DETECTION,
            min_int_confidence=None,
            min_dec_confidence=None,
            delta_m3=None,
            warnings=warnings,
        )

    int_confs = char_confidences[:integer_digits]
    dec_confs = char_confidences[integer_digits:]
    min_int_conf = min(int_confs) if len(int_confs) == integer_digits else None
    min_dec_conf = min(dec_confs) if dec_confs else None

    delta_m3 = (
        integer_m3 - previous_integer_m3
        if integer_m3 is not None and previous_integer_m3 is not None
        else None
    )

    # Priority 2: Confidence / length gate strictly on detector + billable integer digits
    if (
        detector_confidence < cfg.min_detector_confidence
        or not length_matched
        or integer_m3 is None
        or min_int_conf is None
        or min_int_conf < cfg.min_integer_confidence
    ):
        if not length_matched:
            warnings.append("Quantidade de dígitos reconhecidos difere do padrão do hidrômetro.")
        if detector_confidence < cfg.min_detector_confidence:
            warnings.append(
                f"Baixa confiança na detecção do visor ({detector_confidence:.0%})."
            )
        if min_int_conf is not None and min_int_conf < cfg.min_integer_confidence:
            warnings.append(
                f"Baixa confiança nos dígitos inteiros (mínima: {min_int_conf:.0%}). Conferir antes de salvar."
            )
        return ValidationResult(
            status=ValidationStatus.LOW_CONFIDENCE,
            min_int_confidence=min_int_conf,
            min_dec_confidence=min_dec_conf,
            delta_m3=delta_m3,
            warnings=warnings,
        )

    # Priority 3 & 4: Monotonicity & rollover check
    if previous_integer_m3 is not None and integer_m3 < previous_integer_m3:
        max_counter = 10**integer_digits
        if (
            previous_integer_m3 >= int(cfg.rollover_high_ratio * max_counter)
            and integer_m3 <= int(cfg.rollover_low_ratio * max_counter)
        ):
            info_notes.append(
                f"Possível virada do hidrômetro ({previous_integer_m3} → {integer_m3}). Confirme antes de salvar."
            )
            return ValidationResult(
                status=ValidationStatus.ROLLOVER_DETECTED,
                min_int_confidence=min_int_conf,
                min_dec_confidence=min_dec_conf,
                delta_m3=max_counter - previous_integer_m3 + integer_m3,
                warnings=warnings,
                info_notes=info_notes,
            )

        warnings.append(
            f"Leitura atual ({integer_m3} m³) menor que a leitura anterior ({previous_integer_m3} m³). "
            "Verifique o valor ou informe troca de hidrômetro em OBS."
        )
        return ValidationResult(
            status=ValidationStatus.ANOMALY_DECREASE,
            min_int_confidence=min_int_conf,
            min_dec_confidence=min_dec_conf,
            delta_m3=delta_m3,
            warnings=warnings,
        )

    # Priority 5: Consumption spike check
    if delta_m3 is not None and delta_m3 > 0:
        weeks_elapsed = 1.0
        if previous_date is not None and current_date is not None:
            days = max(1, (current_date - previous_date).days)
            weeks_elapsed = max(1.0, days / 7.0)

        base_cap = float(cfg.weekly_spike_cap_m3)
        if unit_avg_weekly_m3 is not None and unit_avg_weekly_m3 > 0:
            base_cap = max(base_cap, cfg.spike_multiplier_vs_avg * unit_avg_weekly_m3)
        allowed_delta = base_cap * weeks_elapsed

        if delta_m3 > allowed_delta:
            warnings.append(
                f"Consumo elevado (+{delta_m3} m³ desde a última leitura). "
                "Verifique possível erro de leitura ou vazamento."
            )
            return ValidationResult(
                status=ValidationStatus.ANOMALY_SPIKE,
                min_int_confidence=min_int_conf,
                min_dec_confidence=min_dec_conf,
                delta_m3=delta_m3,
                warnings=warnings,
            )

    # Priority 6: Soft informational note if only a red decimal digit has low confidence
    if min_dec_conf is not None and min_dec_conf < cfg.min_decimal_confidence:
        info_notes.append(
            f"Dígito decimal (vermelho) parcialmente girado ({min_dec_conf:.0%}); "
            f"m³ inteiro ({integer_m3}) validado com alta confiança ({min_int_conf:.0%})."
        )

    return ValidationResult(
        status=ValidationStatus.OK,
        min_int_confidence=min_int_conf,
        min_dec_confidence=min_dec_conf,
        delta_m3=delta_m3,
        warnings=warnings,
        info_notes=info_notes,
    )
