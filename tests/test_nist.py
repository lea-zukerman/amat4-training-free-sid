"""L4 fixture tests: the NIST reference must load correctly and honestly."""

import numpy as np

from sid.nist import (
    VALID_SETS,
    InvalidSetError,
    list_variants,
    load_clean,
    load_mask,
    load_variant,
)


def test_clean_reference_is_512_unit_range():
    clean = load_clean(1)
    assert clean.shape == (512, 512)
    assert clean.dtype == np.float32
    assert 0.0 <= clean.min() and clean.max() <= 1.0


def test_mask_is_binary_and_matches_the_image():
    mask = load_mask(1)
    assert mask.shape == load_clean(1).shape
    assert mask.dtype == np.bool_


def test_set_4_is_refused_because_its_mask_is_invalid():
    try:
        load_clean(4)
    except InvalidSetError as exc:
        assert "mask is invalid" in str(exc)
        return
    raise AssertionError("set 4 was not refused")


def test_set_6_is_refused_because_it_is_hidden():
    try:
        load_clean(6)
    except InvalidSetError as exc:
        assert "hidden" in str(exc)
        return
    raise AssertionError("set 6 was not refused")


def test_valid_sets_all_load():
    for set_id in VALID_SETS:
        assert load_clean(set_id).shape == (512, 512)


def test_mask_polarity_agrees_with_image_intensity():
    """Which label is foreground is a real defect source, so check it explicitly.

    The mask's majority class is not necessarily the foreground. Whatever the
    convention, the two mask regions must differ clearly in mean intensity --
    if they do not, the mask does not describe this image at all.
    """
    clean, mask = load_clean(1), load_mask(1)
    inside, outside = clean[mask].mean(), clean[~mask].mean()
    assert abs(inside - outside) > 0.1, (
        f"mask regions are not distinguishable in the image "
        f"(inside {inside:.3f} vs outside {outside:.3f})"
    )


def test_variants_are_parsed_and_span_the_grid():
    variants = list_variants(1)
    assert len(variants) == 567
    assert all(v.set_id == 1 for v in variants)
    assert len({v.noise for v in variants}) > 10
    assert len({v.contrast for v in variants}) > 10


def test_a_noisier_variant_is_measurably_noisier():
    """Sanity check that the noise field in the filename means what it says."""
    from sid.source import estimate_noise

    variants = list_variants(1)
    by_noise = sorted(variants, key=lambda v: v.noise)
    low = [v for v in by_noise if v.contrast == by_noise[0].contrast][:1]
    high = [v for v in reversed(by_noise) if v.contrast == by_noise[0].contrast][:1]
    assert low and high

    assert estimate_noise(load_variant(high[0])) > estimate_noise(load_variant(low[0]))
