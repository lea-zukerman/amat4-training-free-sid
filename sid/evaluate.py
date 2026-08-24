"""Basic evaluation: histogram, gradients, copying, diversity.

None of these is PSNR, and that is the point: this is a generative task, so
there is no ground-truth image to score against. What matters instead is that
the samples match the source's *statistics*, do not reproduce its *content*, and
differ from each other.

Copying is the metric that decides whether the method worked at all. It is what
separates a model that learned the image's structure from one that pasted the
image back.
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from scipy.stats import wasserstein_distance

from .patches import PatchBank, extract_patches


def _normalised_hist(img: np.ndarray, bins: int, value_range: tuple[float, float]):
    hist, edges = np.histogram(img.ravel(), bins=bins, range=value_range)
    return hist / max(hist.sum(), 1), edges


# --------------------------------------------------------------------------
# 1. Intensity histogram
# --------------------------------------------------------------------------


def intensity_hist(img: np.ndarray, bins: int = 256):
    return _normalised_hist(img, bins, (0.0, 1.0))


def histogram_distance(a: np.ndarray, b: np.ndarray, bins: int = 256) -> dict:
    """Compare intensity distributions."""
    ha, _ = intensity_hist(a, bins)
    hb, _ = intensity_hist(b, bins)
    centres = np.linspace(0, 1, bins)
    chi2 = 0.5 * np.sum((ha - hb) ** 2 / (ha + hb + 1e-12))
    return {
        "wasserstein": float(wasserstein_distance(centres, centres, ha, hb)),
        "chi2": float(chi2),
    }


# --------------------------------------------------------------------------
# 2. Gradients
# --------------------------------------------------------------------------


def gradient_magnitude(img: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def gradient_stats(img: np.ndarray, bins: int = 128) -> dict:
    mag = gradient_magnitude(img)
    hist, edges = _normalised_hist(mag, bins, (0.0, 4.0))
    return {"magnitude_hist": hist, "bin_edges": edges, "mean_magnitude": float(mag.mean())}


def gradient_distance(a: np.ndarray, b: np.ndarray, bins: int = 128) -> dict:
    """Compare edge/sharpness statistics.

    `mean_ratio` < 1 means `b` is smoother than `a`. If the synthetic set sits
    well below 1.0 against the source, the samples are over-smoothed -- that is
    the measurement that would justify adding a physical noise layer.
    """
    sa, sb = gradient_stats(a, bins), gradient_stats(b, bins)
    centres = np.linspace(0, 4, bins)
    return {
        "wasserstein": float(
            wasserstein_distance(centres, centres, sa["magnitude_hist"], sb["magnitude_hist"])
        ),
        "mean_ratio": float(sb["mean_magnitude"] / max(sa["mean_magnitude"], 1e-12)),
    }


def scale_contrast(img: np.ndarray, blur: float) -> float:
    """Contrast surviving a blur -- how much structure exists above that scale.

    Added during calibration, after samples that matched the source on every
    per-pixel statistic turned out to be fine speckle where the source had large
    round particles. Neither the intensity histogram nor the gradient histogram
    can tell those apart; this can.
    """
    return float(cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=blur, sigmaY=blur).std())


def structure_profile(img: np.ndarray, blurs=(0.0, 2.0, 4.0, 8.0)) -> dict:
    """Contrast as a function of scale."""
    return {f"contrast_blur{b:g}": (img.std() if b == 0 else scale_contrast(img, b)) for b in blurs}


# --------------------------------------------------------------------------
# 3. Patch similarity / copying
# --------------------------------------------------------------------------


def copying_stats(
    synth: np.ndarray,
    source: np.ndarray,
    patch_size: int = 7,
    tau: float = 0.02,
    sample: int = 5000,
    rng: np.random.Generator | None = None,
) -> dict:
    """How close is each synthetic patch to its nearest source patch?

    `copy_fraction` is the share of synthetic patches that are near-exact copies
    (RMS difference per pixel below `tau`). `coverage` is the share of source
    patches used as somebody's nearest neighbour -- low coverage means the
    sampler keeps reusing one small corner of the source.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    bank = PatchBank.build(source, patch_size, max_patches=100_000, rng=rng, n_components=None)
    Q = extract_patches(synth, patch_size)
    if Q.shape[0] > sample:
        Q = Q[rng.choice(Q.shape[0], size=sample, replace=False)]

    dim = patch_size * patch_size
    nn_dist = np.empty(Q.shape[0], dtype=np.float32)
    nn_idx = np.empty(Q.shape[0], dtype=np.int64)
    for start in range(0, Q.shape[0], 512):
        block = Q[start : start + 512]
        d2 = (
            (block**2).sum(axis=1, keepdims=True)
            - 2.0 * (block @ bank.X.T)
            + bank.sq_norms[None, :]
        )
        idx = d2.argmin(axis=1)
        nn_idx[start : start + 512] = idx
        nn_dist[start : start + 512] = np.sqrt(
            np.maximum(np.take_along_axis(d2, idx[:, None], axis=1)[:, 0], 0.0) / dim
        )

    return {
        "median_nn_dist": float(np.median(nn_dist)),
        "copy_fraction": float((nn_dist < tau).mean()),
        "coverage": float(len(np.unique(nn_idx)) / len(bank)),
        "nn_distances": nn_dist,
    }


# --------------------------------------------------------------------------
# 4. Diversity
# --------------------------------------------------------------------------


def ssim(a: np.ndarray, b: np.ndarray, window: int = 11, sigma: float = 1.5) -> float:
    """Structural similarity, numpy/OpenCV only (no scikit-image dependency)."""
    c1, c2 = 0.01**2, 0.03**2

    def blur(x):
        return cv2.GaussianBlur(x, (window, window), sigma)

    mu_a, mu_b = blur(a), blur(b)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    var_a = blur(a * a) - mu_a2
    var_b = blur(b * b) - mu_b2
    cov = blur(a * b) - mu_ab

    num = (2 * mu_ab + c1) * (2 * cov + c2)
    den = (mu_a2 + mu_b2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def diversity_stats(samples: list[np.ndarray]) -> dict:
    """How different are samples drawn with different seeds?"""
    if len(samples) < 2:
        raise ValueError("diversity needs at least two samples")

    rmses, dissims = [], []
    for a, b in combinations(samples, 2):
        rmses.append(float(np.sqrt(np.mean((a - b) ** 2))))
        dissims.append(1.0 - ssim(a, b))

    stack = np.stack(samples)
    return {
        "mean_pairwise_rmse": float(np.mean(rmses)),
        "mean_pairwise_1_minus_ssim": float(np.mean(dissims)),
        "pixel_std_mean": float(stack.std(axis=0).mean()),
        "pixel_std_map": stack.std(axis=0),
    }


# --------------------------------------------------------------------------
# Roll-up
# --------------------------------------------------------------------------


def evaluate_set(
    samples: list[np.ndarray],
    source: np.ndarray,
    patch_size: int = 7,
    tau: float = 0.02,
    rng: np.random.Generator | None = None,
) -> dict:
    """All four metric families for a set of samples against the source."""
    rng = rng if rng is not None else np.random.default_rng(0)
    hists = [histogram_distance(source, s) for s in samples]
    grads = [gradient_distance(source, s) for s in samples]
    copies = [copying_stats(s, source, patch_size, tau, rng=rng) for s in samples]

    def mean_of(dicts, key):
        return float(np.mean([d[key] for d in dicts]))

    src_profile = structure_profile(source)
    syn_profile = {
        key: float(np.mean([structure_profile(s)[key] for s in samples])) for key in src_profile
    }
    diversity = diversity_stats(samples)

    return {
        "hist_wasserstein": mean_of(hists, "wasserstein"),
        "hist_chi2": mean_of(hists, "chi2"),
        "grad_wasserstein": mean_of(grads, "wasserstein"),
        "grad_mean_ratio": mean_of(grads, "mean_ratio"),
        "copy_fraction": mean_of(copies, "copy_fraction"),
        "median_nn_dist": mean_of(copies, "median_nn_dist"),
        "coverage": mean_of(copies, "coverage"),
        "mean_pairwise_rmse": diversity["mean_pairwise_rmse"],
        "mean_pairwise_1_minus_ssim": diversity["mean_pairwise_1_minus_ssim"],
        "pixel_std_mean": diversity["pixel_std_mean"],
        # Scale profile ratios: 1.0 means the sample matches the source at that scale.
        **{f"{key}_ratio": syn_profile[key] / max(src_profile[key], 1e-9) for key in src_profile},
    }
