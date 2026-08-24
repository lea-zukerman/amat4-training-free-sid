"""Gaussian image pyramid, ordered coarse -> fine."""

from __future__ import annotations

import cv2
import numpy as np


def resize(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize to (H, W)."""
    height, width = shape
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def detail_sigmas(pyramid: list[np.ndarray], sigma_max: float = 0.5) -> np.ndarray:
    """How much new information each level adds over an upsample of the one below.

    The sampler uses these as its per-level starting noise levels. A fixed
    geometric decay gets this backwards: with factor 0.75 the finest level carries
    the *most* new detail, so giving it the *least* noise budget leaves it unable
    to synthesise anything and the result is a blurred upsample of a coarse grid.

    Level 0 has nothing below it and starts from pure noise, so it takes `sigma_max`.
    """
    sigmas = [sigma_max]
    for level in range(1, len(pyramid)):
        upsampled = resize(pyramid[level - 1], pyramid[level].shape)
        sigmas.append(float((pyramid[level] - upsampled).std()))
    return np.asarray(sigmas, dtype=np.float32)


def build_pyramid(img: np.ndarray, factor: float = 0.75, min_size: int = 32) -> list[np.ndarray]:
    """Repeatedly downscale by `factor`, blurring first to avoid aliasing.

    Returns levels from coarsest to finest; the last entry is `img` itself.
    """
    if not 0.0 < factor < 1.0:
        raise ValueError(f"factor must be in (0, 1), got {factor}")

    levels = [img.astype(np.float32)]
    current = img.astype(np.float32)
    while True:
        height = int(round(current.shape[0] * factor))
        width = int(round(current.shape[1] * factor))
        if min(height, width) < min_size:
            break
        # Blur with sigma matched to the downscale ratio, then sample.
        sigma = 0.5 / factor
        blurred = cv2.GaussianBlur(current, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
        current = resize(blurred, (height, width))
        levels.append(current)

    levels.reverse()  # coarse -> fine
    return levels
