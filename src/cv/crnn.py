"""Stage 2 Baseline: Lightweight CRNN (CNN + BiLSTM + CTC) for water meter digit recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARSET_DIGITS = "0123456789"
CTC_BLANK_IDX = 0
CHAR_TO_IDX = {ch: idx + 1 for idx, ch in enumerate(CHARSET_DIGITS)}
IDX_TO_CHAR = {idx + 1: ch for idx, ch in enumerate(CHARSET_DIGITS)}
NUM_CTC_CLASSES = len(CHARSET_DIGITS) + 1  # 0 = blank, 1..10 = '0'..'9'


def encode_digits_ctc(text: str) -> list[int]:
    """Encode a digit string into CTC target indices (1..10)."""
    return [CHAR_TO_IDX[ch] for ch in text if ch in CHAR_TO_IDX]


def ctc_greedy_decode(logits: torch.Tensor) -> list[tuple[str, list[float]]]:
    """Greedy CTC decode of `(B, T, C)` logits into `(decoded_str, char_confidences)` per batch item."""
    probs = F.softmax(logits, dim=-1)
    max_probs, pred_indices = probs.max(dim=-1)  # (B, T)

    results: list[tuple[str, list[float]]] = []
    for b in range(pred_indices.shape[0]):
        seq_idx = pred_indices[b].tolist()
        seq_prob = max_probs[b].tolist()
        chars: list[str] = []
        confs: list[float] = []
        prev = CTC_BLANK_IDX
        run_probs: list[float] = []

        for idx, p in zip(seq_idx, seq_prob):
            if idx == CTC_BLANK_IDX:
                if run_probs and confs:
                    confs[-1] = max(run_probs)
                    run_probs = []
                prev = CTC_BLANK_IDX
                continue

            if idx != prev:
                if run_probs and confs:
                    confs[-1] = max(run_probs)
                chars.append(IDX_TO_CHAR[idx])
                confs.append(float(p))
                run_probs = [float(p)]
                prev = idx
            else:
                run_probs.append(float(p))

        if run_probs and confs:
            confs[-1] = max(run_probs)

        results.append(("".join(chars), confs))
    return results


class MeterCRNN(nn.Module):
    """Lightweight CRNN (CNN feature extractor -> 2-layer BiLSTM -> CTC classifier).

    Expects RGB input tensors of shape `(B, 3, 32, 128)` normalized to `[-1, 1]` and outputs
    raw CTC logits of shape `(B, 32, 11)`.
    """

    def __init__(self, num_classes: int = NUM_CTC_CLASSES, hidden_size: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            # (B, 3, 32, 128) -> (B, 64, 16, 64)
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # -> (B, 128, 8, 32)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # -> (B, 256, 4, 32)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            # -> (B, 256, 1, 32)
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 32)),
        )
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.15,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)  # (B, 256, 1, 32)
        feat = feat.squeeze(2).permute(0, 2, 1)  # (B, 32, 256)
        seq, _ = self.rnn(feat)  # (B, 32, 2 * hidden_size)
        return self.classifier(seq)  # (B, 32, num_classes)
