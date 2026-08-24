import numpy as np

from sid.patches import (
    PatchBank,
    extract_patches,
    patch_positions,
    reconstruct_from_patches,
)


def test_extract_patches_shape_and_content():
    img = np.arange(25, dtype=np.float32).reshape(5, 5)
    patches = extract_patches(img, size=3, stride=1)

    assert patches.shape == (9, 9)  # (5-3+1)^2 positions, 3*3 values each
    np.testing.assert_allclose(patches[0], [0, 1, 2, 5, 6, 7, 10, 11, 12])


def test_extract_then_reconstruct_is_identity():
    rng = np.random.default_rng(0)
    img = rng.random((16, 20), dtype=np.float32)
    patches = extract_patches(img, size=5, stride=1)
    out = reconstruct_from_patches(patches, img.shape, size=5, stride=1)
    np.testing.assert_allclose(out, img, atol=1e-5)


def test_strided_roundtrip_covers_every_pixel():
    """A stride that does not divide the image must still cover the edges.

    Without a forced final patch position this leaves an uncovered strip at the
    right and bottom, which reconstruction would render as a black band.
    """
    rng = np.random.default_rng(1)
    img = rng.random((23, 31), dtype=np.float32)
    for stride in (2, 3, 4):
        patches = extract_patches(img, size=7, stride=stride)
        out = reconstruct_from_patches(patches, img.shape, size=7, stride=stride)
        np.testing.assert_allclose(out, img, atol=1e-5, err_msg=f"stride={stride}")


def test_patch_positions_always_reach_the_last_offset():
    positions = patch_positions(23, size=7, stride=4)
    assert positions[0] == 0
    assert positions[-1] == 23 - 7


def test_bank_precomputes_squared_norms_of_distance_space():
    rng = np.random.default_rng(1)
    img = rng.random((30, 30), dtype=np.float32)
    bank = PatchBank.build(img, size=7, n_components=None)

    assert bank.X.shape[1] == 49
    assert bank.size == 7
    np.testing.assert_allclose(bank.sq_norms, (bank.Z**2).sum(axis=1), rtol=1e-5)


def test_bank_subsamples_when_over_budget():
    rng = np.random.default_rng(2)
    img = rng.random((100, 100), dtype=np.float32)
    bank = PatchBank.build(img, size=5, max_patches=1000, rng=np.random.default_rng(0))
    assert bank.X.shape[0] == 1000


def test_pca_reduces_distance_space_but_keeps_full_patches():
    rng = np.random.default_rng(3)
    img = rng.random((60, 60), dtype=np.float32)
    bank = PatchBank.build(img, size=7, n_components=12)

    assert bank.X.shape[1] == 49, "output patches must stay full-dimensional"
    assert bank.Z.shape[1] == 12, "distances must be computed in the reduced space"
    assert bank.components.shape == (12, 49)


def test_pca_projection_approximately_preserves_distances():
    """PCA must keep nearest-neighbour ranking usable, not just shrink the data."""
    y, x = np.mgrid[0:60, 0:60]
    img = (0.5 + 0.4 * np.sin(x / 3.0) * np.cos(y / 4.0)).astype(np.float32)
    full = PatchBank.build(img, size=7, n_components=None)
    reduced = PatchBank.build(img, size=7, n_components=16)

    query = extract_patches(img, 7)[:200]
    d_full = ((query[:, None, :] - full.X[None, :50, :]) ** 2).sum(axis=2)
    zq = reduced.project(query)
    d_red = ((zq[:, None, :] - reduced.Z[None, :50, :]) ** 2).sum(axis=2)

    # The projection only ever discards variance, so it under-estimates distance.
    assert (d_red <= d_full + 1e-4).all()
    assert np.corrcoef(d_full.ravel(), d_red.ravel())[0, 1] > 0.99
