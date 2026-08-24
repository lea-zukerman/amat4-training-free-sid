import numpy as np

from sid.evaluate import (
    copying_stats,
    diversity_stats,
    gradient_distance,
    histogram_distance,
    scale_contrast,
    ssim,
)


def test_histogram_distance_is_zero_for_identical_images():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64), dtype=np.float32)
    d = histogram_distance(img, img)
    assert d["wasserstein"] < 1e-6
    assert d["chi2"] < 1e-6


def test_histogram_distance_grows_with_brightness_shift():
    rng = np.random.default_rng(1)
    img = (rng.random((64, 64), dtype=np.float32) * 0.5).astype(np.float32)
    near = np.clip(img + 0.05, 0, 1).astype(np.float32)
    far = np.clip(img + 0.4, 0, 1).astype(np.float32)
    assert (
        histogram_distance(img, near)["wasserstein"]
        < histogram_distance(img, far)["wasserstein"]
    )


def test_gradient_distance_detects_oversmoothing():
    rng = np.random.default_rng(2)
    sharp = rng.random((64, 64), dtype=np.float32)
    smooth = np.full((64, 64), 0.5, dtype=np.float32)
    d = gradient_distance(sharp, smooth)
    assert d["mean_ratio"] < 0.5, "a flat image must register far weaker gradients"


def test_ssim_is_one_for_identical_and_lower_for_different():
    rng = np.random.default_rng(3)
    a = rng.random((64, 64), dtype=np.float32)
    b = rng.random((64, 64), dtype=np.float32)
    assert abs(ssim(a, a) - 1.0) < 1e-5
    assert ssim(a, b) < 0.5


def test_copying_detects_an_exact_copy():
    rng = np.random.default_rng(4)
    source = rng.random((80, 80), dtype=np.float32)
    stats = copying_stats(source.copy(), source, patch_size=7, rng=np.random.default_rng(0))
    assert stats["copy_fraction"] > 0.95
    assert stats["median_nn_dist"] < 1e-5


def test_copying_is_low_for_unrelated_image():
    rng = np.random.default_rng(5)
    source = rng.random((80, 80), dtype=np.float32)
    other = rng.random((80, 80), dtype=np.float32)
    stats = copying_stats(other, source, patch_size=7, rng=np.random.default_rng(0))
    assert stats["copy_fraction"] < 0.1


def test_diversity_is_zero_for_identical_samples():
    rng = np.random.default_rng(6)
    img = rng.random((32, 32), dtype=np.float32)
    stats = diversity_stats([img, img.copy(), img.copy()])
    assert stats["mean_pairwise_rmse"] < 1e-6
    assert stats["pixel_std_mean"] < 1e-6


def test_diversity_is_positive_for_different_samples():
    rng = np.random.default_rng(7)
    samples = [rng.random((32, 32), dtype=np.float32) for _ in range(3)]
    assert diversity_stats(samples)["mean_pairwise_rmse"] > 0.1


def test_scale_contrast_separates_speckle_from_large_blobs():
    """Calibration needs to see large-scale layout, which no per-pixel statistic
    reports: fine speckle and large round particles can share an intensity
    histogram and a gradient histogram while looking nothing alike."""
    rng = np.random.default_rng(8)
    speckle = rng.normal(0.5, 0.15, (128, 128)).astype(np.float32)

    y, x = np.mgrid[0:128, 0:128]
    blobs = (0.5 + 0.15 * np.sign(np.sin(x / 12.0) * np.cos(y / 12.0))).astype(np.float32)

    assert abs(speckle.std() - blobs.std()) < 0.05, "the two must match at pixel scale"
    assert scale_contrast(blobs, 6.0) > 5 * scale_contrast(speckle, 6.0)
