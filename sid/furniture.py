"""Layer 1 -- figure furniture exclusion.

EMPS images are panels lifted from published papers. They carry burned-in scale
bars, panel letters, axis labels and footers. A patch-based generator has no idea
a scale bar is not part of the specimen, so it will happily reproduce one -- and
that is the single most likely way the generated images end up unusable.

The policy accepts a patch only if it intersects NO excluded pixel. Three
detectors combine, each aimed at a different kind of furniture:

* **border** -- a fixed fraction of the frame edge, where panel letters and
  cropped captions live.
* **extreme components** -- connected regions of saturated black or white above a
  minimum size. Scale bars, text and arrows are drawn in pure white or pure
  black; specimen structure almost never saturates over a large area.
* **straight lines** -- long horizontal or vertical runs of near-constant
  intensity. Scale bars and axis rules are straight; particle edges are not.

Version history is kept deliberately: each policy version records what it was
trying to catch and what it broke. The failures explain the final shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .patches import patch_positions


@dataclass(frozen=True)
class FurniturePolicy:
    """One tunable version of the exclusion policy."""

    name: str
    border_fraction: float = 0.02
    extreme_low: float = 0.02  # below this is "saturated black"
    extreme_high: float = 0.98  # above this is "saturated white"
    extreme_percentile: float | None = None  # if set, also treat the image's own tails as extreme
    min_component_area: int = 40  # ignore specks; real furniture is bigger
    max_component_fraction: float = 0.15  # annotation is small; a substrate is not
    local_contrast: float = 0.25  # furniture stands out from its surroundings
    context_radius: int = 4  # neighbourhood ring used to measure that contrast
    context_fraction: float | None = None  # if set, scale that ring with the panel
    min_stand_out_fraction: float | None = None  # share of a component that must stand out
    line_min_length_fraction: float = 0.12
    line_max_thickness: int = 6
    dilate: int = 3  # grow the mask so patches never clip a furniture edge
    notes: str = ""

    def extremes(self, img: np.ndarray) -> tuple[float, float]:
        """The (low, high) intensities counted as extreme for this image.

        Absolute cut-offs assume annotation is drawn in pure black or pure white.
        Printed figures are rescaled and recompressed, so real burned-in text
        often peaks below the cut and produces no candidate at all. When
        `extreme_percentile` is set, the image's own tails are admitted as well,
        and whichever rule is less strict wins. On a genuinely saturated panel
        the percentile lands at 1.0 and the absolute cut-off still governs.
        """
        low, high = self.extreme_low, self.extreme_high
        if self.extreme_percentile is not None:
            high = min(high, float(np.percentile(img, self.extreme_percentile)))
            low = max(low, float(np.percentile(img, 100.0 - self.extreme_percentile)))
        return low, high

    def radius(self, shape: tuple[int, int]) -> int:
        """Half-width of the neighbourhood used to judge local contrast.

        The window has to be wider than the furniture is thick, or the median
        inside a bar returns the bar's own value and the bar becomes its own
        background. Furniture thickness scales with the panel, so a fixed radius
        tuned on one resolution silently fails on a larger one.
        """
        if self.context_fraction is None:
            return self.context_radius
        return max(self.context_radius, int(round(self.context_fraction * min(shape))))


# Version history. Later entries supersede earlier ones; earlier ones are kept
# because they document what each refinement was for.
POLICY_VERSIONS: list[FurniturePolicy] = [
    FurniturePolicy(
        name="v1-border-only",
        border_fraction=0.03,
        min_component_area=10**9,  # effectively disables component detection
        line_min_length_fraction=2.0,  # and line detection
        notes=(
            "Border trim alone. Fails: EMPS scale bars usually sit INSIDE the "
            "panel, over the specimen, not in a margin."
        ),
    ),
    FurniturePolicy(
        name="v2-extreme-components",
        min_component_area=1,
        notes=(
            "Adds saturated-component detection with no area floor. Fails the "
            "other way: single saturated pixels of real specimen get masked, and "
            "bright particles on a dark substrate are eaten wholesale."
        ),
    ),
    FurniturePolicy(
        name="v3-area-floor",
        min_component_area=40,
        line_min_length_fraction=2.0,
        notes=(
            "Area floor stops the speck problem. Still misses thin scale bars "
            "whose area falls below the floor."
        ),
    ),
    FurniturePolicy(
        name="v4-lines",
        local_contrast=0.0,  # accept any saturated component, as v4 did
        max_component_fraction=1.0,
        notes=(
            "Adds long straight horizontal/vertical run detection, which catches "
            "thin scale bars and axis rules that the area floor lets through. "
            "Fails badly on real EMPS: many panels are specimen-on-black, and an "
            "absolute saturation rule masks the substrate itself. Measured on 60 "
            "images, the worst case kept only 9% of its patch support."
        ),
    ),
    FurniturePolicy(
        name="v5-local-contrast",
        line_max_thickness=10**6,  # thickness test disabled, as v5 had it
        notes=(
            "Requires a saturated component to differ from its surrounding ring "
            "and stay under 15% of the frame, which fixes the substrate problem "
            "for components. The line detector still fails the same way: a large "
            "dark region contains long runs, so it was masked as a sheet of lines "
            "-- 71% of the frame on a specimen-on-black panel."
        ),
    ),
    FurniturePolicy(
        name="v6-thin-lines",
        notes=(
            "Requires a saturated component to also differ from its surrounding "
            "Requires detected lines to be THIN as well as long, so a substrate "
            "can no longer masquerade as a sheet of scale bars. Together with the "
            "local-contrast rule from v5, furniture is now defined by what makes "
            "it furniture -- drawn on top, small, high local contrast, thin -- "
            "rather than by absolute intensity. Fails on printed figures whose "
            "annotation never saturates: measured ZERO recall on ec2cc16d2a, "
            "whose panel letter and scale bar sit at 0.88-0.98 against a 0.52 "
            "background. The furniture was reproduced legibly in generated "
            "samples while the audit reported healthy support."
        ),
    ),
    FurniturePolicy(
        name="v7-relative-extremes",
        extreme_percentile=99.0,
        context_fraction=0.04,
        min_stand_out_fraction=0.30,
        notes=(
            "Two blind spots, both found by measuring recall instead of support. "
            "(1) The saturation cut-off was absolute, so annotation that peaks at "
            "0.976 produced no candidate at all; the image's own 99th percentile "
            "is now admitted as extreme too, and whichever rule is less strict "
            "wins, so saturated panels behave exactly as in v6. (2) The local "
            "contrast window was a fixed 9x9 while the bar is 5-28px thick, so "
            "the median inside the bar returned the bar's own value -- measured "
            "contrast 0.078 against a 0.25 threshold. The window now scales with "
            "the panel. Recall on ec2cc16d2a: 0.00 -> 0.94 letter, 0.83 bar. "
            "Current policy."
        ),
    ),
]

CURRENT_POLICY = POLICY_VERSIONS[-1]


def _border_mask(shape: tuple[int, int], fraction: float) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if fraction <= 0:
        return mask
    dy = int(round(shape[0] * fraction))
    dx = int(round(shape[1] * fraction))
    if dy:
        mask[:dy], mask[-dy:] = True, True
    if dx:
        mask[:, :dx], mask[:, -dx:] = True, True
    return mask


def _stands_out_locally(img: np.ndarray, policy: FurniturePolicy) -> np.ndarray:
    """True where a pixel differs sharply from its local neighbourhood.

    The single idea that separates furniture from specimen: annotation is drawn
    ON TOP of the panel, so it contrasts with whatever is under it. A dark
    substrate, however saturated, blends with itself.

    Compared against a median-blurred copy rather than a mean, so a thin bright
    bar does not drag its own reference up and hide itself.
    """
    if policy.local_contrast <= 0:
        return np.ones(img.shape, dtype=bool)
    radius = policy.radius(img.shape) * 2 + 1
    background = cv2.medianBlur((img * 255).astype(np.uint8), radius | 1).astype(np.float32) / 255
    return np.abs(img - background) >= policy.local_contrast


def _extreme_component_mask(img: np.ndarray, policy: FurniturePolicy) -> np.ndarray:
    """Saturated components that also stand out from their surroundings.

    Absolute intensity alone is not enough, and the failure is severe in both
    directions. Many EMPS panels are specimen-on-black or dark particles on a
    dark substrate; an absolute "saturated black" rule swallows the specimen and
    leaves 9% of patch support. Furniture is drawn ON TOP of the image, so what
    distinguishes it is *local contrast against its neighbourhood*, not its value.

    A component is furniture only if it is saturated AND its median differs from
    the surrounding ring by more than `local_contrast`. It must also not be too
    large a share of the frame -- annotation is small; a substrate is not.
    """
    mask = np.zeros(img.shape, dtype=bool)
    if policy.min_component_area > img.size:
        return mask

    max_area = policy.max_component_fraction * img.size
    ring = np.ones((policy.radius(img.shape) * 2 + 1,) * 2, np.uint8)
    low, high = policy.extremes(img)
    # Needed only by the stand-out rule, and the median blur behind it is not free.
    stands_out = (
        _stands_out_locally(img, policy) if policy.min_stand_out_fraction is not None else None
    )

    for extreme, absolute in (
        (img <= low, img <= policy.extreme_low),
        (img >= high, img >= policy.extreme_high),
    ):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            extreme.astype(np.uint8), connectivity=8
        )
        for label in range(1, count):
            area = stats[label, cv2.CC_STAT_AREA]
            if not (policy.min_component_area <= area <= max_area):
                continue

            component = labels == label

            # A relative extreme threshold always finds a top percentile, so on an
            # image whose specimen IS the brightest thing the candidates are the
            # particles themselves. What separates them from annotation is not
            # brightness but bulk: a solid blob is its own local background, so
            # only its rim stands out, while text and rules stand out throughout.
            # Measured -- specimen discs 0.06, real furniture 0.32-1.00.
            #
            # Only components admitted by the RELATIVE threshold need this test.
            # Genuine saturation is not ambiguous: nothing in a micrograph holds
            # 1.0 over thousands of pixels, so a truly saturated block stays
            # furniture however bulky it is, exactly as in v6.
            if (
                stands_out is not None
                and not absolute[component].mean() >= 0.5
                and stands_out[component].mean() < policy.min_stand_out_fraction
            ):
                continue

            dilated = cv2.dilate(component.astype(np.uint8), ring).astype(bool)
            surround = dilated & ~component
            if not surround.any():
                continue

            contrast = abs(float(np.median(img[component])) - float(np.median(img[surround])))
            if contrast >= policy.local_contrast:
                mask |= component
    return mask


def _straight_line_mask(img: np.ndarray, policy: FurniturePolicy) -> np.ndarray:
    """Long, thin, near-constant horizontal or vertical runs.

    Detected morphologically rather than with a Hough transform: furniture is
    axis-aligned and solid, so an opening with a long 1-pixel-tall (or wide)
    structuring element isolates it while leaving curved specimen edges alone.
    """
    mask = np.zeros(img.shape, dtype=bool)
    if policy.line_min_length_fraction > 1.0:
        return mask

    low, high = policy.extremes(img)
    binary = (
        ((img <= low) | (img >= high)) & _stands_out_locally(img, policy)
    ).astype(np.uint8)
    thickness = policy.line_max_thickness

    for axis, length in (
        (1, int(img.shape[1] * policy.line_min_length_fraction)),
        (0, int(img.shape[0] * policy.line_min_length_fraction)),
    ):
        if length < 3:
            continue
        # Long in one direction...
        long_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (length, 1) if axis == 1 else (1, length)
        )
        long_runs = cv2.morphologyEx(binary, cv2.MORPH_OPEN, long_kernel)

        # ...but also THIN across it. Without this, any large saturated region
        # trivially contains long runs, so a dark substrate is detected as a
        # sheet of lines -- measured at 71% of the frame on a specimen-on-black
        # panel. A scale bar or axis rule is a few pixels thick; a substrate is not.
        thick_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, thickness * 2 + 1) if axis == 1 else (thickness * 2 + 1, 1)
        )
        thick_parts = cv2.morphologyEx(long_runs, cv2.MORPH_OPEN, thick_kernel)
        mask |= (long_runs & ~thick_parts).astype(bool)
    return mask


def furniture_mask(img: np.ndarray, policy: FurniturePolicy = CURRENT_POLICY) -> np.ndarray:
    """True where a pixel is figure furniture and must not enter a patch bank."""
    mask = (
        _border_mask(img.shape, policy.border_fraction)
        | _extreme_component_mask(img, policy)
        | _straight_line_mask(img, policy)
    )
    if policy.dilate > 0 and mask.any():
        kernel = np.ones((policy.dilate, policy.dilate), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    return mask


def patch_acceptance(
    mask: np.ndarray, size: int, stride: int = 1
) -> np.ndarray:
    """Boolean grid: True where a patch touches no excluded pixel.

    Uses an integral image so the test is one subtraction per patch position
    rather than a slice-and-sum, which matters when this runs over every position
    in every pyramid level.
    """
    rows = patch_positions(mask.shape[0], size, stride)
    cols = patch_positions(mask.shape[1], size, stride)
    integral = cv2.integral(mask.astype(np.uint8)).astype(np.int64)

    r0, c0 = rows[:, None], cols[None, :]
    r1, c1 = r0 + size, c0 + size
    excluded = (
        integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]
    )
    return excluded == 0


def mask_pyramid(
    mask: np.ndarray, shapes: list[tuple[int, int]], coverage: float = 0.5
) -> list[np.ndarray]:
    """Downsample an exclusion mask to each pyramid level.

    A coarse pixel is excluded when at least `coverage` of the fine pixels it
    covers were excluded. An any-pixel rule (coverage -> 0) seems safer but is
    not usable: at the coarsest level one pixel covers ~30 fine ones, so an 18%
    fine mask inflates to 48% coarse and leaves zero acceptable patches.

    A majority rule is also the right semantics. Coarse levels carry layout, not
    the pixel-level texture that would let a scale bar be reproduced legibly; a
    coarse pixel that is mostly specimen is usable as specimen.
    """
    out = []
    for shape in shapes:
        if shape == mask.shape:
            out.append(mask)
            continue
        resized = cv2.resize(
            mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA
        )
        out.append(resized >= coverage)
    return out


def support_fraction(
    img: np.ndarray, size: int = 7, stride: int = 1, policy: FurniturePolicy = CURRENT_POLICY
) -> float:
    """Share of patch positions that survive exclusion.

    This is the number to tune the policy on -- not the raw mask area. A policy
    that masks 5% of pixels can destroy 60% of patch support if what it masks is
    scattered, because a patch is rejected if ANY of its pixels is excluded.
    """
    accepted = patch_acceptance(furniture_mask(img, policy), size, stride)
    return float(accepted.mean())
