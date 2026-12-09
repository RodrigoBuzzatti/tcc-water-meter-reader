"""Hard-case image augmentations (glare, dirt/twig occlusions, blur, color jitter) for STR training."""

from __future__ import annotations

import random

import albumentations as A
import cv2
import numpy as np


def add_synthetic_glare(image_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Overlay a soft semi-transparent white reflection gradient simulating glass sky glare."""
    h, w = image_bgr.shape[:2]
    out = image_bgr.astype(np.float32)

    cx = rng.uniform(0.1, 0.9) * w
    cy = rng.uniform(0.0, 1.0) * h
    rx = rng.uniform(0.20, 0.55) * w
    ry = rng.uniform(0.45, 1.10) * h
    alpha = rng.uniform(0.18, 0.52)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    mask = np.exp(-1.5 * dist2) * alpha
    mask_3c = mask[:, :, None]

    glared = out * (1.0 - mask_3c) + 255.0 * mask_3c
    return np.clip(glared, 0, 255).astype(np.uint8)


def add_dirt_or_twig_occlusion(image_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Add subtle translucent dirt smudge or thin dark twig/scratch matching outdoor ground boxes."""
    h, w = image_bgr.shape[:2]
    out = image_bgr.copy()

    # 1. Translucent brownish mud blotch
    if rng.random() < 0.65:
        overlay = out.copy()
        cx = rng.randint(0, max(1, w - 1))
        cy = rng.randint(0, max(1, h - 1))
        ax = rng.randint(max(3, w // 25), max(6, w // 10))
        ay = rng.randint(max(3, h // 12), max(6, h // 4))
        angle = rng.randint(0, 180)
        color = (rng.randint(35, 85), rng.randint(55, 105), rng.randint(75, 130))  # brownish BGR
        cv2.ellipse(overlay, (cx, cy), (ax, ay), angle, 0, 360, color, -1)
        alpha = rng.uniform(0.20, 0.45)
        out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)

    # 2. Thin scratch / twig crossing a small edge
    if rng.random() < 0.45:
        x1 = rng.randint(0, max(1, w - 1))
        y1 = rng.randint(0, max(1, h - 1))
        x2 = int(np.clip(x1 + rng.randint(-w // 5, w // 5), 0, w - 1))
        y2 = int(np.clip(y1 + rng.randint(-h // 2, h // 2), 0, h - 1))
        color = (rng.randint(30, 75), rng.randint(40, 90), rng.randint(55, 110))
        cv2.line(out, (x1, y1), (x2, y2), color, thickness=rng.randint(1, 2), lineType=cv2.LINE_AA)

    return out


class MeterStripAugmenter:
    """Callable augmentation pipeline tailored for mechanical water meter odometer crops."""

    def __init__(
        self,
        glare_prob: float = 0.45,
        dirt_occlusion_prob: float = 0.35,
        blur_prob: float = 0.30,
        color_jitter_prob: float = 0.40,
        seed: int = 42,
    ) -> None:
        self.glare_prob = glare_prob
        self.dirt_occlusion_prob = dirt_occlusion_prob
        self.rng = random.Random(seed)
        self.albu = A.Compose(
            [
                A.Affine(
                    scale=(0.94, 1.04),
                    translate_percent=(-0.03, 0.03),
                    rotate=(-4, 4),
                    shear=(-4, 4),
                    border_mode=cv2.BORDER_REPLICATE,
                    p=0.5,
                ),
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                        A.RandomGamma(gamma_limit=(75, 135), p=1.0),
                    ],
                    p=color_jitter_prob,
                ),
                A.HueSaturationValue(
                    hue_shift_limit=8, sat_shift_limit=25, val_shift_limit=20, p=color_jitter_prob
                ),
                A.OneOf(
                    [
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.MotionBlur(blur_limit=(3, 5), p=1.0),
                    ],
                    p=blur_prob,
                ),
                A.ImageCompression(quality_range=(45, 95), p=0.35),
            ]
        )

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        img = image_bgr
        if self.rng.random() < self.glare_prob:
            img = add_synthetic_glare(img, self.rng)
        if self.rng.random() < self.dirt_occlusion_prob:
            img = add_dirt_or_twig_occlusion(img, self.rng)
        return self.albu(image=img)["image"]
