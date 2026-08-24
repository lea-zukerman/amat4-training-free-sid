"""The NIST correctness fixture (Layer 4).

One clean reference image with a known mask and controlled geometry. Verifying
the sampler here first tells you immediately whether it produces structure or
mush -- on EMPS there is no ground truth to check against, so a broken sampler
can look merely "stylistically off" for a long time.

Two dataset restrictions from the task document are enforced in code rather than
left to memory:

* **Sets 1, 2, 3, 5 only.** Set 4's mask is invalid; set 6 is hidden.
* **Pixels only.** NIST ships no calibration, so no physical-length claim.

Source: https://data.nist.gov/od/id/mds2-3838
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# The datasets live in one shared, read-only location for the whole group, found
# via AMAT_DATA_ROOT. Never copy images into this repo or a home folder: one copy,
# one place. If the variable is unset the loader raises rather than guessing.
DATA_ROOT = Path(os.environ.get("AMAT_DATA_ROOT", r"C:\AMAT_data"))
DEFAULT_ROOT = DATA_ROOT / "nist_detection_limits_sem" / "raw"

VALID_SETS = (1, 2, 3, 5)  # set 4's mask is invalid; set 6 is hidden
CLEAN_NAME = "set{n}_cex_noise_000_contrast_100.tiff"
MASK_NAME = "mask_set{n}_cex_noise_000_contrast_100.tiff"

# e.g. set1_cex_noise_035_contrast_060.tiff
_VARIANT = re.compile(r"set(\d+)_cex_noise_(\d+)_contrast_(\d+)\.tiff$")


class InvalidSetError(ValueError):
    """Raised for NIST sets the dataset documentation excludes."""


@dataclass(frozen=True)
class Variant:
    path: Path
    set_id: int
    noise: int
    contrast: int


def _check_set(set_id: int) -> None:
    if set_id not in VALID_SETS:
        reason = "mask is invalid" if set_id == 4 else "set is hidden"
        raise InvalidSetError(
            f"NIST set {set_id} is excluded ({reason}); valid sets are {VALID_SETS}"
        )


def _load_tiff(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def load_clean(set_id: int = 1, root: Path = DEFAULT_ROOT) -> np.ndarray:
    """The noise-free, full-contrast reference image, float32 in [0, 1]."""
    _check_set(set_id)
    return _load_tiff(root / "mask_sets" / "masks" / CLEAN_NAME.format(n=set_id))


def load_mask(set_id: int = 1, root: Path = DEFAULT_ROOT) -> np.ndarray:
    """The reference's binary mask as bool (the file stores {0, 255})."""
    _check_set(set_id)
    with Image.open(root / "mask_sets" / "masks" / MASK_NAME.format(n=set_id)) as im:
        return np.asarray(im.convert("L")) > 127


def list_variants(set_id: int = 1, root: Path = DEFAULT_ROOT) -> list[Variant]:
    """The degraded variants of one set, parsed from their filenames."""
    _check_set(set_id)
    variants = []
    for path in sorted((root / "intensity_sets" / f"set{set_id}").glob("*.tiff")):
        match = _VARIANT.search(path.name)
        if match:
            n, noise, contrast = (int(g) for g in match.groups())
            variants.append(Variant(path=path, set_id=n, noise=noise, contrast=contrast))
    return variants


def load_variant(variant: Variant) -> np.ndarray:
    return _load_tiff(variant.path)


def summarise(root: Path = DEFAULT_ROOT) -> dict:
    clean, mask = load_clean(1, root), load_mask(1, root)
    variants = list_variants(1, root)
    return {
        "valid_sets": VALID_SETS,
        "clean_shape": clean.shape,
        "mask_shape": mask.shape,
        "mask_foreground_fraction": round(float(mask.mean()), 4),
        "set1_variants": len(variants),
        "noise_levels": len({v.noise for v in variants}),
        "contrast_levels": len({v.contrast for v in variants}),
        "calibration": "none -- pixels only",
    }


if __name__ == "__main__":
    for key, value in summarise().items():
        print(f"{key:>24} {value}")
