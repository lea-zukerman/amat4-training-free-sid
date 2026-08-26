"""Layer 1 recall gate: real furniture on a real EMPS panel must be caught.

Every other furniture test uses a synthetic panel whose furniture is written as
exactly 1.0. Real burned-in annotation is not saturated -- print-quality figures
are rescaled and recompressed, so the panel letter and the scale bar on
`ec2cc16d2a` peak at 0.92-0.976 against a 0.52 background. That is bright to the
eye and invisible to an absolute saturation threshold.

This file exists because the policy scored a measured recall of ZERO on that
image while the audit reported healthy patch support, and the furniture was then
reproduced legibly in generated samples. Support fraction measures precision
only; nothing measured recall, so nothing could catch it.
"""

import numpy as np

from sid.data import load_image
from sid.furniture import furniture_mask, support_fraction
from sid.source import crop_status_bar

STEM = "ec2cc16d2a"

# Ground truth, read off the image and confirmed visually: a panel letter "(b)"
# top-left, and a "100 nm" caption above its scale bar rule, bottom-right.
FURNITURE_BOXES = {
    "panel letter (b)": (18, 62, 18, 80),
    "100 nm caption and bar": (410, 460, 428, 620),
}
# Inside those boxes the furniture is the bright part: it sits at ~0.90 against a
# ~0.52 background, so this threshold separates them with a wide margin.
FURNITURE_LEVEL = 0.85


def real_panel():
    return crop_status_bar(load_image(STEM))


def furniture_recall(mask, box):
    r0, r1, c0, c1 = box
    is_furniture = real_panel()[r0:r1, c0:c1] >= FURNITURE_LEVEL
    assert is_furniture.any(), "ground-truth box contains no furniture pixels"
    return float(mask[r0:r1, c0:c1][is_furniture].mean())


def test_unsaturated_furniture_is_still_furniture():
    """The premise, stated as measurements rather than as an impression.

    Both items are plainly bright to the eye, and neither presents a saturated
    core big enough for an absolute-threshold detector to act on: the scale bar
    never reaches 0.98 at all, and the panel letter reaches it on only 16 pixels
    across the whole frame -- well under the 40-pixel area floor that exists to
    ignore specks. An absolute saturation rule therefore sees nothing to test.
    """
    from sid.furniture import CURRENT_POLICY

    raw = real_panel()
    saturated = int((raw >= CURRENT_POLICY.extreme_high).sum())
    assert saturated < CURRENT_POLICY.min_component_area, (
        f"{saturated} saturated pixels frame-wide; this image was chosen because "
        "its furniture cannot form a saturated component above the area floor"
    )

    for name, (r0, r1, c0, c1) in FURNITURE_BOXES.items():
        bright = raw[r0:r1, c0:c1][raw[r0:r1, c0:c1] >= FURNITURE_LEVEL]
        assert bright.mean() > 0.85, f"{name} was expected to be visibly bright"


def test_real_panel_letter_is_masked():
    recall = furniture_recall(furniture_mask(real_panel()), FURNITURE_BOXES["panel letter (b)"])
    assert recall >= 0.80, f"panel letter recall {recall:.2f}, must be >= 0.80"


def test_real_scale_bar_is_masked():
    recall = furniture_recall(
        furniture_mask(real_panel()), FURNITURE_BOXES["100 nm caption and bar"]
    )
    assert recall >= 0.80, f"scale bar recall {recall:.2f}, must be >= 0.80"


def test_recall_is_not_bought_by_masking_the_specimen():
    """The other half of the gate: catching furniture must not eat the image.

    Without this, any policy that masks everything scores perfect recall. The
    specimen region is sampled away from both ground-truth boxes.
    """
    raw = real_panel()
    mask = furniture_mask(raw)
    specimen = mask[100:400, 100:400]
    assert specimen.mean() < 0.05, f"specimen region {100 * specimen.mean():.1f}% masked"
    assert support_fraction(raw) > 0.70, "patch support collapsed on a usable source"


def test_no_furniture_patch_survives_into_the_bank():
    """The gate as Layer 2 enforces it, on the real image rather than a synthetic one."""
    from sid.patches import PatchBank

    raw = real_panel()
    mask = furniture_mask(raw)
    bank = PatchBank.build(raw, size=7, max_patches=10**9, n_components=None, exclude=mask)
    assert bank.X.max() < FURNITURE_LEVEL, (
        f"a patch containing furniture-level brightness ({bank.X.max():.3f}) "
        "survived into the bank"
    )
