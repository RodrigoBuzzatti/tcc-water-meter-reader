"""Train Experiment E3: Fine-tune pre-trained PARSeq-tiny on water meter crops + ONNX export."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.train_crnn import MeterCropDataset, seed_everything
from src.config import PROJECT_ROOT, load_yaml_config
from src.cv.augmentations import MeterStripAugmenter
from src.cv.metrics import evaluate_predictions
from src.cv.recognizer import decode_parseq_digit_logits, load_parseq_model


class ParseqDigitExportWrapper(nn.Module):
    """Wraps PARSeq to output only the first 11 logits (`[E]` + `'0'..'9'`) for clean ONNX deployment."""

    def __init__(self, parseq_model: nn.Module) -> None:
        super().__init__()
        self.parseq = parseq_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.parseq(x)  # (B, 26, 95)
        return logits[:, :, :11]  # (B, 26, 11)


def parseq_plm_loss(model: nn.Module, images: torch.Tensor, labels: tuple[str, ...], device: torch.device) -> torch.Tensor:
    """Compute PARSeq Permutation Language Modeling cross-entropy loss (FP32 safe for GTX 1650)."""
    tgt = model.tokenizer.encode(list(labels), device)
    memory = model.model.encode(images)

    tgt_perms = model.gen_tgt_perms(tgt)
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    tgt_padding_mask = (tgt_in == model.pad_id) | (tgt_in == model.eos_id)

    loss = torch.zeros((), device=device)
    loss_numel = 0
    n = int((tgt_out != model.pad_id).sum().item())
    for i, perm in enumerate(tgt_perms):
        tgt_mask, query_mask = model.generate_attn_masks(perm)
        out = model.model.decode(
            tgt_in, memory, tgt_mask, tgt_padding_mask, tgt_query_mask=query_mask
        )
        logits = model.model.head(out).flatten(end_dim=1)
        loss = loss + n * F.cross_entropy(logits, tgt_out.flatten(), ignore_index=model.pad_id)
        loss_numel += n
        if i == 1:
            tgt_out = torch.where(tgt_out == model.eos_id, model.pad_id, tgt_out)
            n = int((tgt_out != model.pad_id).sum().item())

    return loss / max(1, loss_numel)


@torch.no_grad()
def evaluate_parseq(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    preds: list[str] = []
    targets: list[str] = []
    int_lens: list[int] = []
    for imgs, labels, int_digits in loader:
        imgs = imgs.to(device)
        logits = model(imgs).detach().cpu().numpy()
        for b in range(logits.shape[0]):
            txt, _ = decode_parseq_digit_logits(logits[b])
            preds.append(txt)
        targets.extend(labels)
        int_lens.extend(int(x) for x in int_digits)
    return evaluate_predictions(preds, targets, int_lens)


def main() -> int:
    cfg = load_yaml_config("recognizer_parseq.yaml")
    parser = argparse.ArgumentParser(description="Fine-tune PARSeq on water meter crops (Experiment E3).")
    parser.add_argument("--crops-dir", type=Path, default=PROJECT_ROOT / "data/processed/crops_dataset")
    parser.add_argument("--arch", type=str, default=str(cfg.get("architecture", "parseq_tiny")))
    parser.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 40)))
    parser.add_argument("--batch-size", type=int, default=int(cfg.get("batch_size", 32)))
    parser.add_argument("--lr", type=float, default=float(cfg.get("learning_rate", 3e-4)))
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--seed", type=int, default=int(cfg.get("seed", 42)))
    parser.add_argument("--out-name", type=str, default="recognizer_parseq")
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
        glare_prob=float(augs_cfg.get("glare_prob", 0.50)),
        dirt_occlusion_prob=float(augs_cfg.get("dirt_occlusion_prob", 0.40)),
        blur_prob=float(augs_cfg.get("blur_prob", 0.35)),
        color_jitter_prob=float(augs_cfg.get("color_jitter_prob", 0.45)),
        seed=args.seed,
    )

    train_ds = MeterCropDataset(df_train, args.crops_dir, use_clahe=use_clahe, augmenter=augmenter)
    val_ds = MeterCropDataset(df_val, args.crops_dir, use_clahe=use_clahe, augmenter=None)
    test_ds = MeterCropDataset(df_test, args.crops_dir, use_clahe=use_clahe, augmenter=None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = load_parseq_model(arch=args.arch, device=str(device), pretrained=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=float(cfg.get("weight_decay", 1e-4))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = models_dir / f"{args.out_name}.pt"

    print("=" * 64)
    print(f"Experiment E3 — Fine-Tuning {args.arch} on {device} (use_clahe={use_clahe})")
    print(f"  Train={len(train_ds)} | Val={len(val_ds)} | Test={len(test_ds)} | Epochs={args.epochs}")
    print("=" * 64)

    # Epoch 0 zero-shot check on val
    val0 = evaluate_parseq(model, val_loader, device)
    print(
        f"Epoch 00 (Zero-Shot) | val_int={val0['integer_exact_match']:.1%} | "
        f"val_full={val0['full_exact_match']:.1%} | val_CER={val0['cer']:.4f}"
    )

    best_score = val0["integer_exact_match"] * 0.6 + val0["full_exact_match"] * 0.4 - val0["cer"] * 0.1
    torch.save({"model_state_dict": model.state_dict(), "val_metrics": val0, "epoch": 0}, best_ckpt)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = parseq_plm_loss(model, imgs, labels, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_ds))
        val_m = evaluate_parseq(model, val_loader, device)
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
    test_m = evaluate_parseq(model, test_loader, device)
    print("-" * 64)
    print(f"PARSeq fine-tuning finished in {elapsed:.1f}s (best epoch {ckpt['epoch']})")
    print(
        f"[IEEE TEST] int_exact={test_m['integer_exact_match']:.2%} | "
        f"full_exact={test_m['full_exact_match']:.2%} | "
        f"CER={test_m['cer']:.4f} | MAE={test_m['mae_m3']:.2f} m3"
    )

    # Export clean ONNX-safe digit-only model on CPU
    from scripts.export_onnx import export_parseq_onnx

    onnx_path = models_dir / f"{args.out_name}.onnx"
    export_parseq_onnx(best_ckpt, onnx_path, arch=args.arch, max_length=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
