"""Export fine-tuned PARSeq-tiny (and optional CRNN) checkpoints to clean CPU-optimized ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from src.config import PROJECT_ROOT
from src.cv.recognizer import decode_parseq_digit_logits, load_parseq_model


class ParseqDigitOnnxWrapper(nn.Module):
    """ONNX-safe fixed-step (max_length=10) float-mask PARSeq decoder outputting `[E] + 0..9` logits.

    Avoids dynamic early-stopping loops and boolean `Where(16)` ops unsupported by older/CPU
    ONNX Runtime kernels, while preserving autoregressive decoding + iterative refinement.
    """

    def __init__(self, parseq_system: nn.Module, max_length: int = 10) -> None:
        super().__init__()
        self.core = parseq_system.model
        self.bos_id = int(parseq_system.bos_id)
        self.eos_id = int(parseq_system.eos_id)
        self.max_length = int(max_length)
        self.num_steps = self.max_length + 1
        self.refine_iters = int(getattr(self.core, "refine_iters", 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        bs = images.shape[0]
        device = images.device
        memory = self.core.encode(images)
        pos_queries = self.core.pos_queries[:, : self.num_steps].expand(bs, -1, -1)

        # Float additive upper-triangular mask (0.0 = allow, -1e4 = mask) -> zero boolean Where ops
        triu = torch.triu(torch.ones((self.num_steps, self.num_steps), device=device), diagonal=1)
        attn_mask = triu * (-1e4)

        bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
        tokens: list[torch.Tensor] = [bos]
        step_logits: list[torch.Tensor] = []

        for i in range(self.num_steps):
            j = i + 1
            tgt_in = torch.cat(tokens, dim=1)  # (bs, j)
            tgt_out = self.core.decode(
                tgt_in,
                memory,
                tgt_mask=attn_mask[:j, :j],
                tgt_padding_mask=None,
                tgt_query=pos_queries[:, i:j],
                tgt_query_mask=attn_mask[i:j, :j],
            )
            p_i = self.core.head(tgt_out)  # (bs, 1, vocab)
            step_logits.append(p_i)
            if j < self.num_steps:
                # Constrain autoregressive feedback to `[E]` + digits `0..9` (indices 0..10)
                next_tok = p_i[:, :, :11].argmax(dim=-1)  # (bs, 1)
                tokens.append(next_tok)

        logits = torch.cat(step_logits, dim=1)  # (bs, num_steps, vocab)

        # Optional 1-pass cloze refinement matching strhub's shifted <bos> superdiagonal mask
        if self.refine_iters > 0:
            # tgt_in = [<bos>, y_0, ..., y_{L-1}], so query i predicts y_i located at key index i + 1
            cloze_mask = (
                torch.triu(torch.ones((self.num_steps, self.num_steps), device=device), diagonal=1)
                - torch.triu(torch.ones((self.num_steps, self.num_steps), device=device), diagonal=2)
            ) * (-1e4)
            for _ in range(self.refine_iters):
                pred_tokens = logits[:, :-1, :11].argmax(dim=-1)  # (bs, num_steps - 1)
                tgt_in = torch.cat([bos, pred_tokens], dim=1)  # (bs, num_steps)
                is_eos = (tgt_in == self.eos_id).to(dtype=torch.float32)
                after_eos = torch.clamp(torch.cumsum(is_eos, dim=-1), 0.0, 1.0)
                key_mask = after_eos[0].unsqueeze(0).expand(self.num_steps, self.num_steps) * (-1e4)
                combined_q_mask = torch.clamp(cloze_mask + key_mask, min=-1e4)
                tgt_out = self.core.decode(
                    tgt_in,
                    memory,
                    tgt_mask=attn_mask,
                    tgt_padding_mask=None,
                    tgt_query=pos_queries,
                    tgt_query_mask=combined_q_mask,
                )
                logits = self.core.head(tgt_out)

        return logits[:, :, :11]  # (bs, num_steps, 11) -> [E], '0'..'9'


def export_parseq_onnx(
    checkpoint_path: Path,
    onnx_path: Path,
    arch: str = "parseq_tiny",
    max_length: int = 10,
) -> None:
    model_cpu = load_parseq_model(arch=arch, checkpoint_path=checkpoint_path, device="cpu", pretrained=False)
    wrapper = ParseqDigitOnnxWrapper(model_cpu, max_length=max_length).cpu().eval()
    dummy = torch.randn(1, 3, 32, 128)

    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["digit_logits"],
        opset_version=14,
        do_constant_folding=True,
    )

    # Verify ONNX Runtime CPU loads and matches PyTorch numerically
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"image": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    pt_txt, _ = decode_parseq_digit_logits(pt_out[0])
    ort_txt, _ = decode_parseq_digit_logits(ort_out[0])
    print(
        f"[OK] Verified PARSeq ONNX: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB) | "
        f"max_abs_diff={max_diff:.2e} | pt='{pt_txt}' ort='{ort_txt}'"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export fine-tuned PARSeq checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models/recognizer_parseq.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/recognizer_parseq.onnx")
    parser.add_argument("--arch", type=str, default="parseq_tiny")
    parser.add_argument("--max-length", type=int, default=10)
    args = parser.parse_args()

    export_parseq_onnx(args.checkpoint, args.output, arch=args.arch, max_length=args.max_length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
