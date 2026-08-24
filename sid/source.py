"""Rank EMPS images and pick a clean, statistically stationary source.

The method models an image by the empirical distribution of its patches, which
assumes that distribution is roughly the same everywhere in the frame. A source
whose left half is dense particles and whose right half is empty resin violates
that assumption, and the sampler will produce incoherent mixtures. Source choice
therefore matters more here than it would for a model trained on a whole dataset.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .data import DEFAULT_ROOT, list_stems, load_image
from .manifest import eligible_sources, load_manifest

# Immerkaer's kernel: zero response to any locally quadratic surface, so what
# survives is noise rather than structure.
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def estimate_noise(img: np.ndarray) -> float:
    """Immerkaer's fast estimate of the noise standard deviation."""
    response = cv2.filter2D(img, ddepth=-1, kernel=_IMMERKAER)
    height, width = img.shape
    return float(
        np.abs(response).sum() * np.sqrt(0.5 * np.pi) / (6.0 * (width - 2) * (height - 2))
    )


STRUCTURE_BLUR = 2.0


def sharpness(img: np.ndarray, blur: float = 0.0) -> float:
    """Variance of the Laplacian -- the standard focus measure."""
    smoothed = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=blur, sigmaY=blur) if blur > 0 else img
    return float(cv2.Laplacian(smoothed, ddepth=cv2.CV_32F).var())


def contrast(img: np.ndarray) -> float:
    """1st-to-99th percentile range, robust to a few saturated pixels."""
    low, high = np.percentile(img, [1, 99])
    return float(high - low)


def homogeneity(img: np.ndarray, blocks: int = 4) -> float:
    """Spread of local statistics across the frame; lower means more stationary."""
    rows = np.array_split(img, blocks, axis=0)
    tiles = [tile for row in rows for tile in np.array_split(row, blocks, axis=1)]
    means = np.array([t.mean() for t in tiles])
    stds = np.array([t.std() for t in tiles])
    return float(means.std() + stds.std())


def crop_status_bar(img: np.ndarray, var_threshold: float = 1e-4) -> np.ndarray:
    """Drop near-constant rows at the bottom (burnt-in microscope status bars).

    A status bar left in the source would be cut into the patch bank and then
    scattered through every synthetic image as bright rectangular debris.
    """
    row_var = img.var(axis=1)
    cut = img.shape[0]
    while cut > 1 and row_var[cut - 1] < var_threshold:
        cut -= 1
    # Only trust the crop if it removes a plausible bar rather than most of the frame.
    return img[:cut] if cut >= int(0.5 * img.shape[0]) else img


def score_image(img: np.ndarray) -> dict:
    """Combined desirability score; higher is better.

    Both reward terms are measured on a blurred copy. Grain inflates every naive
    quality measure -- it raises the Laplacian variance by ~20x and widens the
    1-99 percentile range -- so a score built on raw measurements ranks the
    noisiest images highest no matter how large a noise penalty is bolted on.
    Removing the grain from the measurements first, and only then applying the
    noise penalty, makes the two terms independent and the ranking stable.
    """
    noise = estimate_noise(img)
    smoothed = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=STRUCTURE_BLUR, sigmaY=STRUCTURE_BLUR)
    metrics = {
        "noise": noise,
        "sharpness": sharpness(img),  # raw focus measure, reported for reference
        "structure": sharpness(img, blur=STRUCTURE_BLUR),  # noise-robust, drives the score
        "contrast": contrast(smoothed),
        "homogeneity": homogeneity(img),
        "height": int(img.shape[0]),
        "width": int(img.shape[1]),
    }
    # Reward structure and contrast, penalise noise and non-stationarity.
    metrics["score"] = float(
        metrics["contrast"]
        * np.sqrt(metrics["structure"])
        / (1.0 + 40.0 * noise)
        / (1.0 + 4.0 * metrics["homogeneity"])
    )
    return metrics


def rank_sources(
    root: Path = DEFAULT_ROOT,
    limit: int | None = None,
    min_side: int = 400,
    eligible_only: bool = True,
) -> list[dict]:
    """Score candidate source images and return them best-first.

    Ranking is itself a selection decision, so by default it sees only eligible
    sources -- train split, no DOI shared with the hidden test set. Ranking over
    all 465 would let hidden data influence which source gets chosen.
    """
    stems = list_stems(root)
    if eligible_only:
        stems = [s for s in stems if s in set(eligible_sources(load_manifest(root)))]

    results = []
    for stem in stems[:limit]:
        img = crop_status_bar(load_image(stem, root))
        if min(img.shape) < min_side:
            continue
        results.append({"stem": stem, **score_image(img)})
    return sorted(results, key=lambda r: r["score"], reverse=True)


if __name__ == "__main__":
    print(f"{'rank':>4} {'stem':>12} {'score':>9} {'noise':>7} {'struct':>9} {'contr':>6} {'homog':>6}")
    for i, r in enumerate(rank_sources()[:15], 1):
        print(
            f"{i:>4} {r['stem']:>12} {r['score']:>9.2f} {r['noise']:>7.4f} "
            f"{r['structure']:>9.5f} {r['contrast']:>6.3f} {r['homogeneity']:>6.3f}"
        )
