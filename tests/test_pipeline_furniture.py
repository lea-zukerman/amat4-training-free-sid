"""Layer 2 gate at the pipeline boundary: a bank cannot be built unmasked by accident.

`patch_acceptance` is already verified to drop every patch that touches an
excluded pixel. The gap this file closes is different, and it is the one the
document asks for as an *assertion*: the exclusion step can be **skipped
silently**. `build_banks` takes `exclude_pyramid=None` as its default and builds a
full bank without complaint, so a caller that simply does not pass a mask gets a
model containing scale bars and no indication that anything is missing.

That is not hypothetical. `make_panel.py` reached `build_model` this way, which
means the panel format intended for presentation was generated without the
Layer-1 guard while every other driver applied it.

The document's wording is unconditional -- Layer 1 gate: "no accepted patch
touches figure furniture"; Layer 2 task: "Apply the Layer-1 exclusion mask before
building the bank, and assert that no stored patch intersects an exclusion pixel."
"""

import numpy as np

from sid.pipeline import build_model


def panel_with_a_scale_bar(size: int = 192) -> np.ndarray:
    """A specimen-like field carrying burned-in furniture, at working resolution."""
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0.45, 0.08, (size, size)), 0, 1).astype(np.float32)
    img[150:156, 30:120] = 1.0  # scale bar
    img[12:28, 12:26] = 1.0  # panel letter
    return img


def test_build_model_excludes_furniture_by_default():
    """The default path must not put a scale bar into the model."""
    banks, _, _ = build_model(panel_with_a_scale_bar(), patch_size=7)
    hottest = max(float(b.X.max()) for b in banks if b is not None)
    assert hottest < 0.99, f"a furniture patch reached the bank (max {hottest:.3f})"


def test_build_model_records_that_exclusion_was_applied():
    """Provenance, not pixels: a bank must carry whether the guard ran.

    Checking the pixels alone cannot distinguish 'masked' from 'this source had
    no furniture', so the fact has to be recorded at build time.
    """
    banks, _, _ = build_model(panel_with_a_scale_bar(), patch_size=7)
    assert all(b.exclusion_applied for b in banks if b is not None)


def test_skipping_exclusion_has_to_be_asked_for_explicitly():
    """The escape hatch exists -- like `allow_hidden` -- but must be deliberate."""
    banks, _, _ = build_model(panel_with_a_scale_bar(), patch_size=7, exclude_furniture=False)
    assert not any(b.exclusion_applied for b in banks if b is not None)
    hottest = max(float(b.X.max()) for b in banks if b is not None)
    assert hottest >= 0.99, "opting out should give the unguarded bank, for comparison"


def test_the_assertion_fires_on_an_unguarded_model():
    """The Layer-2 deliverable: an assertion that fails loudly, tested by failing."""
    from sid.pipeline import FurnitureLeak, assert_furniture_excluded

    guarded, _, _ = build_model(panel_with_a_scale_bar(), patch_size=7)
    assert_furniture_excluded(guarded)  # must not raise

    unguarded, _, _ = build_model(
        panel_with_a_scale_bar(), patch_size=7, exclude_furniture=False
    )
    try:
        assert_furniture_excluded(unguarded)
    except FurnitureLeak as exc:
        assert "furniture" in str(exc).lower()
        return
    raise AssertionError("assertion did not fire on a bank built without exclusion")


def test_a_caller_supplied_mask_is_preferred_over_recomputing():
    """Callers that computed the mask at full resolution must be able to pass it.

    Downsampling a source before masking loses thin furniture, so the drivers
    build the mask on the raw frame. `build_model` has to accept that mask rather
    than force a second, worse one computed from the already-resized source.
    """
    source = panel_with_a_scale_bar()
    mask = np.zeros(source.shape, dtype=bool)
    mask[150:156, 30:120] = True
    mask[12:28, 12:26] = True

    banks, _, _ = build_model(source, patch_size=7, exclude=mask)
    hottest = max(float(b.X.max()) for b in banks if b is not None)
    assert hottest < 0.99
    assert all(b.exclusion_applied for b in banks if b is not None)
