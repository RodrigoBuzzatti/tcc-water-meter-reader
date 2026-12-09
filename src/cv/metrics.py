"""Evaluation metrics for water meter reading recognition (Exact Match, Integer Match, CER, MAE m3)."""

from __future__ import annotations

from typing import Sequence


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], targets: Sequence[str]) -> float:
    """Compute corpus Character Error Rate (sum of edit distances / total target characters)."""
    total_edits = sum(levenshtein_distance(p, t) for p, t in zip(preds, targets))
    total_chars = sum(len(t) for t in targets)
    return float(total_edits) / float(max(1, total_chars))


def evaluate_predictions(
    preds: Sequence[str],
    targets: Sequence[str],
    integer_digits_list: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute full exact-match, billing-critical integer exact-match, CER, and MAE (m3)."""
    n = len(targets)
    if n == 0:
        return {
            "n_samples": 0.0,
            "full_exact_match": 0.0,
            "integer_exact_match": 0.0,
            "cer": 1.0,
            "integer_cer": 1.0,
            "mae_m3": 0.0,
        }

    int_lens = list(integer_digits_list) if integer_digits_list is not None else [5] * n

    full_matches = sum(1 for p, t in zip(preds, targets) if p == t)

    int_preds: list[str] = []
    int_targets: list[str] = []
    int_matches = 0
    abs_errors: list[float] = []

    for pred, tgt, int_n in zip(preds, targets, int_lens):
        p_int = pred[:int_n]
        t_int = tgt[:int_n]
        int_preds.append(p_int)
        int_targets.append(t_int)
        if p_int == t_int:
            int_matches += 1
        if p_int.isdigit() and len(p_int) == int_n and t_int.isdigit():
            abs_errors.append(abs(int(p_int) - int(t_int)))

    return {
        "n_samples": float(n),
        "full_exact_match": full_matches / n,
        "integer_exact_match": int_matches / n,
        "cer": compute_cer(preds, targets),
        "integer_cer": compute_cer(int_preds, int_targets),
        "mae_m3": float(sum(abs_errors) / len(abs_errors)) if abs_errors else 0.0,
    }
