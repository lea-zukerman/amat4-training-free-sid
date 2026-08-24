import numpy as np

from sid.display import joint_window, occupancy


def test_source_occupancy_is_255_against_itself():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64), dtype=np.float32)
    assert abs(occupancy(img, img) - 255.0) < 1e-3


def test_occupancy_halves_when_range_halves():
    rng = np.random.default_rng(1)
    source = rng.random((64, 64), dtype=np.float32)
    faded = (source * 0.5 + 0.25).astype(np.float32)  # same content, half the range
    assert abs(occupancy(faded, source) - 127.5) < 1.0


def test_joint_window_spans_all_images():
    dark = np.full((16, 16), 0.1, dtype=np.float32)
    bright = np.full((16, 16), 0.9, dtype=np.float32)
    low, high = joint_window([dark, bright], low=0.0, high=100.0)
    assert low <= 0.1 + 1e-6 and high >= 0.9 - 1e-6


def test_joint_window_is_not_per_image():
    """One shared window is the whole point: a faded sample must not be stretched
    to look full-contrast, because that hides the defect the panel should show."""
    rng = np.random.default_rng(2)
    source = rng.random((64, 64), dtype=np.float32)
    faded = (source * 0.4 + 0.3).astype(np.float32)

    shared_low, shared_high = joint_window([source, faded])
    own_low, own_high = joint_window([faded])
    assert (shared_high - shared_low) > (own_high - own_low)
