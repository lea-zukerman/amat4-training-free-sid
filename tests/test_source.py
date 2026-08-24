import numpy as np

from sid.source import crop_status_bar, estimate_noise, homogeneity, score_image, sharpness


def test_noise_estimate_grows_with_added_noise():
    rng = np.random.default_rng(0)
    clean = np.full((128, 128), 0.5, dtype=np.float32)
    noisy = (clean + rng.normal(0, 0.05, clean.shape)).astype(np.float32)
    assert estimate_noise(noisy) > estimate_noise(clean)
    assert abs(estimate_noise(noisy) - 0.05) < 0.02


def test_sharpness_is_higher_for_edges_than_flat():
    flat = np.full((64, 64), 0.5, dtype=np.float32)
    edges = np.zeros((64, 64), dtype=np.float32)
    edges[:, ::4] = 1.0
    assert sharpness(edges) > sharpness(flat)


def test_crop_status_bar_removes_constant_bottom_rows():
    rng = np.random.default_rng(1)
    img = rng.random((100, 80), dtype=np.float32)
    img[90:, :] = 0.0  # a burnt-in microscope status bar
    assert crop_status_bar(img).shape[0] == 90


def test_crop_status_bar_keeps_normal_images_intact():
    rng = np.random.default_rng(2)
    img = rng.random((100, 80), dtype=np.float32)
    assert crop_status_bar(img).shape == img.shape


def test_crop_status_bar_refuses_to_eat_most_of_the_image():
    """A mostly-blank frame must not be cropped down to a sliver."""
    img = np.zeros((100, 80), dtype=np.float32)
    img[:10] = np.random.default_rng(3).random((10, 80))
    assert crop_status_bar(img).shape == img.shape


def test_homogeneity_is_lower_for_uniform_texture():
    rng = np.random.default_rng(3)
    uniform = rng.normal(0.5, 0.1, (128, 128)).astype(np.float32)
    split = uniform.copy()
    split[:64] = 0.0  # half black, half texture -> strongly non-stationary
    assert homogeneity(uniform) < homogeneity(split)


def test_score_prefers_clean_over_noisy_version_of_same_image():
    rng = np.random.default_rng(4)
    y, x = np.mgrid[0:128, 0:128]
    clean = (0.5 + 0.35 * np.sin(x / 6.0) * np.cos(y / 7.0)).astype(np.float32)
    noisy = np.clip(clean + rng.normal(0, 0.12, clean.shape), 0, 1).astype(np.float32)
    assert score_image(clean)["score"] > score_image(noisy)["score"]
