"""Layer 1 gate: no accepted patch may touch figure furniture."""

import numpy as np

from sid.furniture import (
    CURRENT_POLICY,
    POLICY_VERSIONS,
    furniture_mask,
    patch_acceptance,
    support_fraction,
)


def synthetic_panel():
    """A specimen-like field with a burned-in scale bar and a panel letter."""
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0.45, 0.08, (200, 200)), 0, 1).astype(np.float32)
    img[150:158, 20:90] = 1.0  # scale bar: long, thin, saturated white
    img[10:26, 10:22] = 1.0  # panel letter "A"
    return img


def test_scale_bar_is_masked():
    mask = furniture_mask(synthetic_panel())
    assert mask[150:158, 20:90].all(), "the scale bar must be fully excluded"


def test_panel_letter_is_masked():
    assert furniture_mask(synthetic_panel())[10:26, 10:22].all()


def test_specimen_texture_is_mostly_kept():
    mask = furniture_mask(synthetic_panel())
    interior = mask[60:140, 100:190]  # away from all furniture
    assert interior.mean() < 0.02, "specimen texture must survive"


def test_no_accepted_patch_touches_furniture():
    """The Layer-2 gate, checked directly rather than trusted."""
    img = synthetic_panel()
    mask = furniture_mask(img)
    size, stride = 7, 1
    accepted = patch_acceptance(mask, size, stride)

    from sid.patches import patch_positions

    rows = patch_positions(img.shape[0], size, stride)
    cols = patch_positions(img.shape[1], size, stride)
    rng = np.random.default_rng(0)
    checked = 0
    for i in rng.choice(len(rows), size=min(40, len(rows)), replace=False):
        for j in rng.choice(len(cols), size=min(40, len(cols)), replace=False):
            if accepted[i, j]:
                r, c = rows[i], cols[j]
                assert not mask[r : r + size, c : c + size].any()
                checked += 1
    assert checked > 0, "no accepted patches were sampled"


def test_clean_image_loses_support_only_to_the_border():
    """On a clean image no detector should fire, so the border sets the floor.

    The border costs more support than its own area: a 2% border dilated by 3px
    rejects every patch that overlaps it, which is ~10% of positions at 200x200.
    That is the price of the policy on a clean image, and it is worth knowing.
    """
    rng = np.random.default_rng(1)
    clean = np.clip(rng.normal(0.5, 0.1, (200, 200)), 0, 1).astype(np.float32)

    from sid.furniture import _extreme_component_mask, _straight_line_mask

    assert not _extreme_component_mask(clean, CURRENT_POLICY).any()
    assert not _straight_line_mask(clean, CURRENT_POLICY).any()
    assert support_fraction(clean) > 0.85


def test_furniture_reduces_support_measurably():
    assert support_fraction(synthetic_panel()) < 0.95


def test_scattered_mask_costs_far_more_support_than_its_area():
    """Why support fraction, not mask area, is the number to tune on.

    A patch is rejected if ANY of its pixels is excluded, so a small scattered
    mask can destroy most of the bank while a larger contiguous one barely dents
    it. Tuning on mask area would hide this entirely.
    """
    rng = np.random.default_rng(2)
    base = np.clip(rng.normal(0.5, 0.05, (200, 200)), 0, 1).astype(np.float32)

    # Blobs, not single pixels: the area floor correctly ignores specks, so a
    # scatter of lone pixels would test nothing at all.
    scattered = base.copy()
    for _ in range(30):
        y, x = rng.integers(20, 170, 2)
        scattered[y : y + 8, x : x + 8] = 1.0  # 30 blobs, 1920 px total

    contiguous = base.copy()
    contiguous[:63, :63] = 1.0  # ~2x the area, all in one block

    mask_s = furniture_mask(scattered)
    mask_c = furniture_mask(contiguous)
    assert mask_c.sum() > mask_s.sum(), "contiguous case must mask more pixels"

    support_s = patch_acceptance(mask_s, 7, 1).mean()
    support_c = patch_acceptance(mask_c, 7, 1).mean()
    assert support_s < support_c, "yet scattered furniture must cost more support"


def test_bank_excludes_furniture_patches():
    """The Layer-2 gate as the bank actually enforces it."""
    from sid.patches import PatchBank

    img = synthetic_panel()
    mask = furniture_mask(img)
    full = PatchBank.build(img, size=7, max_patches=10**9, n_components=None)
    clean = PatchBank.build(img, size=7, max_patches=10**9, n_components=None, exclude=mask)

    assert len(clean) < len(full)
    # No stored patch may contain a saturated value from the bar or the letter.
    assert clean.X.max() < 0.99, "a furniture patch survived into the bank"


def test_mask_pyramid_keeps_substantial_furniture_at_coarse_scales():
    """A solid furniture block must still be excluded after downsampling."""
    from sid.furniture import mask_pyramid

    mask = np.zeros((200, 200), dtype=bool)
    mask[80:130, 40:160] = True  # a solid annotation block

    for level in mask_pyramid(mask, [(50, 50), (100, 100), (200, 200)]):
        assert level.any(), "furniture vanished at a coarse level"


def test_mask_pyramid_does_not_inflate_until_no_patches_remain():
    """The failure that broke the first full pipeline run.

    With an any-pixel rule, one masked fine pixel poisons every coarse pixel
    covering it. On a real source an 18% fine mask became 48% at the coarsest
    level and left zero acceptable patches. A majority rule keeps the coarse
    mask proportional to the fine one.
    """
    from sid.furniture import mask_pyramid, patch_acceptance

    rng = np.random.default_rng(5)
    mask = np.zeros((192, 192), dtype=bool)
    for _ in range(40):  # scattered furniture, ~18% coverage
        y, x = rng.integers(0, 180, 2)
        mask[y : y + 12, x : x + 12] = True

    shapes = [(34, 34), (61, 61), (108, 108), (192, 192)]
    levels = mask_pyramid(mask, shapes)

    assert levels[0].mean() < 2.0 * mask.mean(), "coarse mask inflated out of proportion"
    for shape, level in zip(shapes, levels):
        assert patch_acceptance(level, 7, 1).any(), f"no patches survive at {shape}"


def test_usable_levels_drops_levels_too_small_for_the_patch():
    """A large patch cannot fit a small coarse level; that must not be an error.

    Broke the first optimisation sweep: an 11x11 patch on a 34x34 coarse level
    raised instead of letting the caller drop that level.
    """
    from sid.patches import build_banks, usable_levels
    from sid.pyramid import build_pyramid

    rng = np.random.default_rng(6)
    img = np.clip(rng.normal(0.5, 0.15, (192, 192)), 0, 1).astype(np.float32)
    pyramid = build_pyramid(img, factor=0.75, min_size=32)

    banks = build_banks(pyramid, size=15, n_components=None)
    kept_pyramid, kept_banks = usable_levels(pyramid, banks, min_bank=200)

    assert len(kept_banks) == len(kept_pyramid)
    assert all(b is not None and len(b) >= 200 for b in kept_banks)
    assert kept_pyramid[-1].shape == img.shape, "the finest level must always survive"


def test_usable_levels_raises_only_when_nothing_is_usable():
    from sid.patches import usable_levels

    try:
        usable_levels([np.zeros((8, 8), np.float32)], [None], min_bank=200)
    except ValueError as exc:
        assert "no pyramid level" in str(exc)
        return
    raise AssertionError("expected a clear error when every level is unusable")


def test_policy_versions_are_ordered_and_documented():
    assert POLICY_VERSIONS[-1] is CURRENT_POLICY
    assert all(v.notes for v in POLICY_VERSIONS), "each version records what it fixed/broke"
    assert len({v.name for v in POLICY_VERSIONS}) == len(POLICY_VERSIONS)


def test_specimen_on_black_background_survives():
    """The v4 failure, measured on real EMPS and kept as a regression test.

    Many EMPS panels are bright particles on a black substrate. An absolute
    "saturated black is furniture" rule masks the substrate itself: on the worst
    real image it left 9% of patch support. The substrate is the specimen.
    """
    rng = np.random.default_rng(3)
    img = np.clip(rng.normal(0.01, 0.006, (200, 200)), 0, 1).astype(np.float32)
    for cy, cx in [(60, 60), (60, 140), (140, 60), (140, 140)]:
        y, x = np.mgrid[0:200, 0:200]
        img[(y - cy) ** 2 + (x - cx) ** 2 < 22**2] = 0.75

    assert support_fraction(img) > 0.7, "a dark substrate must not be masked away"


def test_annotation_on_a_black_background_is_still_caught():
    """The other half: local contrast must not become an excuse to miss furniture."""
    rng = np.random.default_rng(4)
    img = np.clip(rng.normal(0.01, 0.006, (200, 200)), 0, 1).astype(np.float32)
    img[150:157, 30:130] = 1.0  # white scale bar on the black substrate

    assert furniture_mask(img)[150:157, 30:130].all()


def test_border_only_policy_misses_an_interior_scale_bar():
    """The documented failure of v1, kept as a regression test.

    EMPS scale bars sit inside the panel over the specimen, so a border trim
    cannot see them. This is why the policy grew past v1.
    """
    v1 = POLICY_VERSIONS[0]
    mask = furniture_mask(synthetic_panel(), v1)
    assert not mask[150:158, 20:90].any(), "v1 is expected to miss the interior bar"
