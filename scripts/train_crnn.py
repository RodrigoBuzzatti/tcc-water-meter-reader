"""Train Experiment E2: Lightweight CRNN (CNN + BiLSTM + CTC) baseline on GTX 1650 + ONNX export."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.config import PROJECT_ROOT, load_yaml_config
from src.cv.augmentations import MeterStripAugmenter
from src.cv.crnn import CTC_BLANK_IDX, MeterCRNN, ctc_greedy_decode, encode_digits_ctc
from src.cv.metrics import evaluate_predictions
from src.cv.recognizer import preprocess_strip_bgr
from src.cv.rectifier import apply_lab_clahe


class MeterCropDataset(Dataset):
    """Dataset of rectified horizontal odometer strips + digit strings."""

    def __init__(
        self,
        df: pd.DataFrame,
        crops_dir: Path,
        use_clahe: bool = True,
        augmenter: MeterStripAugmenter | None = None,
    ) -> None:
        self.records = df.to_dict("records")
        self.crops_dir = crops_dir
        self.use_clahe = use_clahe
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, int]:
        row = self.records[idx]
        img_path = self.crops_dir / "images" / row["split"] / row["filename"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Crop not found: {img_path}")
        if self.augmenter is not None:
            img = self.augmenter(img)
        if self.use_clahe:
            img = apply_lab_clahe(img)
        tensor = torch.from_numpy(preprocess_strip_bgr(img)[0])  # (3, 32, 128)
        return tensor, str(row["reading_digits"]), int(row["integer_digits"])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_crnn(
    model: MeterCRNN,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    preds: list[str] = []
    targets: list[str] = []
    int_lens: list[int] = []
    for imgs, labels, int_digits in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        decoded = ctc_greedy_decode(logits)
        preds.extend(txt for txt, _ in decoded)
        targets.extend(labels)
        int_lens.extend(int(x) for x in int_digits)
    return evaluate_predictions(preds, targets, int_lens)


def main() -> int:
    cfg = load_yaml_config("recognizer_crnn.yaml")
    parser = argparse.ArgumentParser(description="Train CRNN baseline (Experiment E2).")
    parser.add_argument("--crops-dir", type=Path, default=PROJECT_ROOT / "data/processed/crops_dataset")
    parser.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 60)))
    parser.add_argument("--batch-size", type=int, default=int(cfg.get("batch_size", 32)))
    parser.add_argument("--lr", type=float, default=float(cfg.get("learning_rate", 1e-3)))
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--seed", type=int, default=int(cfg.get("seed", 42)))
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_clahe = not args.no_clahe and bool(cfg.get("use_clahe", True))

    df = pd.read_csv(args.crops_dir / "manifest.csv", dtype={"reading_digits": str})
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    augs_cfg = cfg.get("augmentations", {})
    augmenter = MeterStripAugmenter(
        glare_prob=float(augs_cfg.get("glare_prob", 0.45)),
        dirt_occlusion_prob=float(augs_cfg.get("dirt_occlusion_prob", 0.35)),
        blur_prob=float(augs_cfg.get("blur_prob", 0.30)),
        color_jitter_prob=float(augs_cfg.get("color_jitter_prob", 0.40)),
        seed=args.seed,
    )

    train_ds = MeterCropDataset(df_train, args.crops_dir, use_clahe=use_clahe, augmenter=augmenter)
    val_ds = MeterCropDataset(df_val, args.crops_dir, use_clahe=use_clahe, augmenter=None)
    test_ds = MeterCropDataset(df_test, args.crops_dir, use_clahe=use_clahe, augmenter=None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MeterCRNN().to(device)
    criterion = nn.CTCLoss(blank=CTC_BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=float(cfg.get("weight_decay", 1e-4))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = models_dir / "recognizer_crnn.pt"

    print("=" * 64)
    print(f"Experiment E2 — Training CRNN Baseline on {device} (use_clahe={use_clahe})")
    print(f"  Train={len(train_ds)} | Val={len(val_ds)} | Test={len(test_ds)} | Epochs={args.epochs}")
    print("=" * 64)

    best_score = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device)
            encoded = [encode_digits_ctc(lbl) for lbl in labels]
            target_lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long, device=device)
            targets = torch.tensor([idx for e in encoded for idx in e], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)  # (B, T, C)
            log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T, B, C)
            input_lengths = torch.full(
                size=(imgs.size(0),), fill_value=logits.size(1), dtype=torch.long, device=device
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_ds))
        val_m = evaluate_crnn(model, val_loader, device)
        # Prioritize integer billing accuracy, breaking ties with full exact match & lower CER
        score = val_m["integer_exact_match"] * 0.6 + val_m["full_exact_match"] * 0.4 - val_m["cer"] * 0.1
        is_best = score > best_score
        if is_best:
            best_score = score
            torch.save(
                {"model_state_dict": model.state_dict(), "val_metrics": val_m, "epoch": epoch},
                best_ckpt,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or is_best:
            mark = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
                f"val_int={val_m['integer_exact_match']:.1%} | "
                f"val_full={val_m['full_exact_match']:.1%} | "
                f"val_CER={val_m['cer']:.4f}{mark}"
            )

    elapsed = time.perf_counter() - t0
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = evaluate_crnn(model, test_loader, device)
    print("-" * 64)
    print(f"CRNN Training finished in {elapsed:.1f}s (best epoch {ckpt['epoch']})")
    print(
        f"[IEEE TEST] int_exact={test_m['integer_exact_match']:.2%} | "
        f"full_exact={test_m['full_exact_match']:.2%} | "
        f"CER={test_m['cer']:.4f} | MAE={test_m['mae_m3']:.2f} m3"
    )

    # Export ONNX on CPU
    model_cpu = MeterCRNN().cpu().eval()
    model_cpu.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=True)["model_state_dict"])
    onnx_path = models_dir / "recognizer_crnn.onnx"
    dummy = torch.randn(1, 3, 32, 128)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"[OK] Exported CRNN ONNX to: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
