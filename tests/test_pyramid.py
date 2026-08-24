import numpy as np

from sid.pyramid import build_pyramid, resize


def test_pyramid_is_coarse_to_fine_and_ends_at_original():
    img = np.random.default_rng(0).random((128, 96), dtype=np.float32)
    levels = build_pyramid(img, factor=0.75, min_size=32)

    assert levels[-1].shape == img.shape
    np.testing.assert_allclose(levels[-1], img)
    sizes = [min(lv.shape) for lv in levels]
    assert sizes == sorted(sizes), "levels must run coarse -> fine"
    assert sizes[0] >= 32


def test_pyramid_stops_before_min_size():
    img = np.zeros((200, 200), dtype=np.float32)
    levels = build_pyramid(img, factor=0.5, min_size=50)
    assert all(min(lv.shape) >= 50 for lv in levels)


def test_resize_preserves_constant_value():
    img = np.full((40, 40), 0.3, dtype=np.float32)
    out = resize(img, (17, 23))
    assert out.shape == (17, 23)
    np.testing.assert_allclose(out, 0.3, atol=1e-5)
