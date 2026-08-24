import numpy as np

from sid.denoiser import denoise_image, denoise_patches
from sid.patches import PatchBank


def make_bank():
    """A small random bank; plain helper, not a pytest fixture (pytest is unavailable).

    `n_components=None` keeps distances exact, so the limit-case tests below check
    the true closed form rather than its PCA approximation.
    """
    rng = np.random.default_rng(0)
    X = rng.random((50, 9), dtype=np.float32)
    return PatchBank(X=X, size=3)


def test_small_sigma_returns_nearest_neighbour():
    """sigma -> 0: the softmax collapses onto the single closest bank patch."""
    bank = make_bank()
    query = bank.X[7] + 0.01
    out = denoise_patches(query[None], bank, sigma=1e-3, topk=None)
    np.testing.assert_allclose(out[0], bank.X[7], atol=1e-4)


def test_large_sigma_returns_bank_mean():
    """sigma -> inf: all weights equalise, so the output is the mean of the bank."""
    bank = make_bank()
    query = np.full((1, 9), 0.5, dtype=np.float32)
    out = denoise_patches(query, bank, sigma=1e4, topk=None)
    np.testing.assert_allclose(out[0], bank.X.mean(axis=0), atol=1e-3)


def test_bank_member_is_a_fixed_point():
    """A clean patch already in the bank comes back as itself."""
    bank = make_bank()
    out = denoise_patches(bank.X[[3]], bank, sigma=1e-3, topk=None)
    np.testing.assert_allclose(out[0], bank.X[3], atol=1e-4)


def test_output_lies_in_convex_hull_of_bank():
    """A convex combination can never exceed the bank's per-coordinate range."""
    bank = make_bank()
    rng = np.random.default_rng(1)
    queries = (rng.random((20, 9), dtype=np.float32) * 3.0 - 1.0).astype(np.float32)
    out = denoise_patches(queries, bank, sigma=0.2, topk=None)
    assert (out >= bank.X.min(axis=0) - 1e-5).all()
    assert (out <= bank.X.max(axis=0) + 1e-5).all()


def test_no_nan_for_tiny_sigma():
    """log-sum-exp must keep tiny sigma numerically safe."""
    bank = make_bank()
    rng = np.random.default_rng(2)
    queries = rng.random((20, 9), dtype=np.float32)
    out = denoise_patches(queries, bank, sigma=1e-6, topk=None)
    assert np.isfinite(out).all()


def test_topk_matches_full_bank_when_k_is_full():
    bank = make_bank()
    rng = np.random.default_rng(3)
    queries = rng.random((10, 9), dtype=np.float32)
    full = denoise_patches(queries, bank, sigma=0.1, topk=None)
    topk = denoise_patches(queries, bank, sigma=0.1, topk=len(bank))
    np.testing.assert_allclose(full, topk, atol=1e-5)


def test_effective_support_spans_one_to_bank_size():
    """N_eff bounds the averaging: 1 = one patch dominates, N = uniform weights."""
    from sid.denoiser import effective_support

    bank = make_bank()
    rng = np.random.default_rng(6)
    queries = rng.random((10, 9), dtype=np.float32)

    sharp = effective_support(queries, bank, sigma=1e-3, topk=None)
    broad = effective_support(queries, bank, sigma=1e4, topk=None)

    assert np.allclose(sharp, 1.0, atol=1e-4), "tiny sigma must select one patch"
    assert np.allclose(broad, len(bank), rtol=1e-3), "huge sigma must weight all equally"


def test_effective_support_grows_with_sigma():
    """The knob that trades sharpness against copying, made measurable."""
    from sid.denoiser import effective_support

    bank = make_bank()
    rng = np.random.default_rng(7)
    queries = rng.random((20, 9), dtype=np.float32)

    values = [
        np.median(effective_support(queries, bank, sigma=s, topk=None))
        for s in (0.1, 0.3, 1.0, 3.0)
    ]
    assert all(a < b for a, b in zip(values, values[1:])), values
    assert values[0] < 2.0 < values[-1], values


def test_denoise_image_preserves_shape_and_range():
    rng = np.random.default_rng(4)
    img = rng.random((24, 24), dtype=np.float32)
    bank = PatchBank.build(img, size=5, n_components=None)
    noisy = (img + rng.normal(0, 0.1, img.shape)).astype(np.float32)

    out = denoise_image(noisy, bank, sigma=0.1)
    assert out.shape == img.shape
    # Denoising toward the bank must move us closer to the clean image.
    assert np.abs(out - img).mean() < np.abs(noisy - img).mean()


def test_pca_denoising_tracks_exact_denoising():
    """The PCA shortcut must change the answer only marginally, not qualitatively."""
    y, x = np.mgrid[0:64, 0:64]
    img = (0.5 + 0.4 * np.sin(x / 3.0) * np.cos(y / 4.0)).astype(np.float32)
    rng = np.random.default_rng(5)
    noisy = np.clip(img + rng.normal(0, 0.08, img.shape), 0, 1).astype(np.float32)

    exact = denoise_image(noisy, PatchBank.build(img, 7, n_components=None), sigma=0.08)
    approx = denoise_image(noisy, PatchBank.build(img, 7, n_components=16), sigma=0.08)

    assert np.abs(exact - approx).mean() < 0.02


def test_query_stride_still_covers_the_whole_image():
    """Striding the query grid must not leave uncovered (black) bands."""
    y, x = np.mgrid[0:53, 0:47]
    img = (0.5 + 0.3 * np.sin(x / 3.0) * np.cos(y / 4.0)).astype(np.float32)
    bank = PatchBank.build(img, size=7, n_components=None)

    out = denoise_image(img, bank, sigma=0.05, stride=3)
    assert out.shape == img.shape
    assert out.min() > 0.01, "a zero pixel means some region was covered by no patch"
