"""Extract, store, and re-assemble overlapping image patches.

A patch bank IS the model here: a finite empirical prior over image patches at
one scale. Nothing is fitted -- the bank is built by cutting, not by learning.

Two accelerations live in this module, both standard for patch-based methods and
both necessary to make CPU sampling practical:

* **PCA projection.** Distances are computed in a low-dimensional subspace
  (`Z`), while the weighted average that produces the output still uses the full
  patches (`X`). 7x7 natural-image patches concentrate almost all their variance
  in the first ~16 principal components, so nearest-neighbour ranking survives
  while the distance gemm shrinks by 3x.
* **Strided positions.** Patches can be taken every `stride` pixels. The final
  position is always forced to the last valid offset, so every pixel stays
  covered by at least one patch and reconstruction never leaves holes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def patch_positions(length: int, size: int, stride: int) -> np.ndarray:
    """Offsets for one axis, always including the last valid position.

    Without the forced final offset, `stride > 1` can leave a strip at the right
    or bottom edge covered by no patch at all, which reconstruction would render
    as a black band.
    """
    if length < size:
        raise ValueError(f"axis length {length} smaller than patch size {size}")
    positions = list(range(0, length - size + 1, stride))
    if positions[-1] != length - size:
        positions.append(length - size)
    return np.asarray(positions, dtype=np.intp)


def patch_grid_shape(shape: tuple[int, int], size: int, stride: int) -> tuple[int, int]:
    """Number of patch positions along each axis."""
    return (
        len(patch_positions(shape[0], size, stride)),
        len(patch_positions(shape[1], size, stride)),
    )


def extract_patches(img: np.ndarray, size: int, stride: int = 1) -> np.ndarray:
    """Every `size`x`size` patch on the strided grid, flattened to (N, size*size)."""
    rows = patch_positions(img.shape[0], size, stride)
    cols = patch_positions(img.shape[1], size, stride)
    windows = sliding_window_view(img, (size, size))[np.ix_(rows, cols)]
    return np.ascontiguousarray(windows.reshape(-1, size * size), dtype=np.float32)


def gaussian_window(size: int, relative_sigma: float = 0.25) -> np.ndarray:
    """Separable Gaussian weights over a patch, peaked at its centre."""
    offsets = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    sigma = max(relative_sigma * size, 1e-3)
    line = np.exp(-0.5 * (offsets / sigma) ** 2)
    return np.outer(line, line).astype(np.float32)


def reconstruct_from_patches(
    patches: np.ndarray,
    out_shape: tuple[int, int],
    size: int,
    stride: int = 1,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """Inverse of `extract_patches`: average all patches covering each pixel.

    `window` weights each patch's contribution by position within the patch.
    A uniform average (window=None) is the textbook EPLL aggregation, but every
    pixel then blends ~(size/stride)^2 independently denoised patches that
    disagree with each other, and the sampler applies that blur once per step --
    dozens of times per image. The blur is self-reinforcing, because a blurred
    image retrieves blurred neighbours from the bank. A centre-peaked window lets
    each pixel be dominated by the patch it sits at the middle of, which keeps
    detail while still blending smoothly across patch boundaries.

    Vectorised over patch positions -- it loops `size*size` times (49 for 7x7)
    rather than once per patch. This runs inside the sampler's innermost loop,
    so a per-patch Python loop would dominate total runtime.
    """
    rows = patch_positions(out_shape[0], size, stride)
    cols = patch_positions(out_shape[1], size, stride)
    square = patches.reshape(len(rows), len(cols), size, size)

    acc = np.zeros(out_shape, dtype=np.float32)
    weight = np.zeros(out_shape, dtype=np.float32)

    # Patch (i, j) element (di, dj) lands at pixel (rows[i] + di, cols[j] + dj),
    # so for a fixed offset the whole grid of patches maps in one indexed add.
    for di in range(size):
        target_rows = rows + di
        for dj in range(size):
            idx = np.ix_(target_rows, cols + dj)
            w = 1.0 if window is None else float(window[di, dj])
            acc[idx] += w * square[:, :, di, dj]
            weight[idx] += w

    np.maximum(weight, 1e-8, out=weight)
    return acc / weight


@dataclass
class PatchBank:
    """A finite empirical prior: the patches of one image at one scale.

    `X` holds the full patches used to form the output average; `Z` holds the
    (optionally PCA-reduced) coordinates used only for distance computation.
    """

    X: np.ndarray  # (N, d) float32 -- full patches
    size: int
    Z: np.ndarray | None = None  # (N, k) float32 -- distance-space coordinates
    mean: np.ndarray | None = None  # (d,) PCA mean, None when no projection
    components: np.ndarray | None = None  # (k, d) PCA basis, None when no projection
    # Provenance, not a pixel property: inspecting X cannot tell "furniture was
    # excluded" apart from "this source had none", and only the first is a guard.
    exclusion_applied: bool = False
    sq_norms: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.Z is None:
            self.Z = self.X
        self.sq_norms = (self.Z**2).sum(axis=1).astype(np.float32)

    def project(self, Y: np.ndarray) -> np.ndarray:
        """Map query patches into the same space `Z` lives in."""
        if self.components is None:
            return np.ascontiguousarray(Y, dtype=np.float32)
        return np.ascontiguousarray((Y - self.mean) @ self.components.T, dtype=np.float32)

    @classmethod
    def build(
        cls,
        img: np.ndarray,
        size: int,
        stride: int = 1,
        max_patches: int = 30_000,
        rng: np.random.Generator | None = None,
        n_components: int | None = 16,
        exclude: np.ndarray | None = None,
    ) -> "PatchBank":
        """Build a bank, optionally dropping patches that touch excluded pixels.

        `exclude` is a boolean mask the size of `img`, normally a figure-furniture
        mask from `sid.furniture`. A patch is dropped if ANY of its pixels is
        excluded -- a generator that ingests half a scale bar will reproduce it.
        """
        X = extract_patches(img, size, stride)
        if exclude is not None:
            from .furniture import patch_acceptance

            keep = patch_acceptance(exclude, size, stride).reshape(-1)
            if not keep.any():
                raise ValueError(
                    f"furniture exclusion removed every {size}x{size} patch from a "
                    f"{img.shape} level; the mask covers {100 * exclude.mean():.0f}% of it"
                )
            X = np.ascontiguousarray(X[keep])
        if X.shape[0] > max_patches:
            rng = rng if rng is not None else np.random.default_rng(0)
            idx = rng.choice(X.shape[0], size=max_patches, replace=False)
            X = np.ascontiguousarray(X[idx])

        applied = exclude is not None
        if n_components is None or n_components >= X.shape[1]:
            return cls(X=X, size=size, exclusion_applied=applied)

        mean = X.mean(axis=0)
        centred = X - mean
        # Economy SVD of the (N, d) patch matrix; d is tiny (49), so this is cheap.
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        components = np.ascontiguousarray(vt[:n_components], dtype=np.float32)
        return cls(
            X=X,
            size=size,
            Z=np.ascontiguousarray(centred @ components.T, dtype=np.float32),
            mean=mean.astype(np.float32),
            components=components,
            exclusion_applied=applied,
        )

    def __len__(self) -> int:
        return self.X.shape[0]


def build_banks(
    pyramid: list[np.ndarray],
    size: int,
    stride: int = 1,
    max_patches: int = 30_000,
    rng: np.random.Generator | None = None,
    n_components: int | None = 16,
    exclude_pyramid: list[np.ndarray] | None = None,
) -> list[PatchBank]:
    """One PatchBank per pyramid level, preserving the coarse-to-fine order.

    `exclude_pyramid` supplies a per-level exclusion mask; build it with
    `sid.furniture.mask_pyramid` so the mask is downsampled conservatively.
    """
    masks = exclude_pyramid or [None] * len(pyramid)
    banks = []
    for level, mask in zip(pyramid, masks):
        if min(level.shape) < size:
            # A coarse level smaller than the patch cannot carry a bank at all.
            banks.append(None)
            continue
        try:
            banks.append(PatchBank.build(level, size, stride, max_patches, rng, n_components, mask))
        except ValueError:
            # Exclusion emptied this level. Coarse levels are small, so a mask
            # costs them proportionally far more patches than it costs the fine
            # ones; the caller drops these rather than sampling from nothing.
            banks.append(None)
    return banks


def usable_levels(
    pyramid: list[np.ndarray], banks: list[PatchBank | None], min_bank: int = 200
) -> tuple[list[np.ndarray], list[PatchBank]]:
    """Drop leading coarse levels whose bank is missing or too small to model.

    Returns the trimmed pyramid and banks. Sampling from a bank of ten patches
    produces noise dressed as structure, so it is better to start one level finer.
    """
    keep = next(
        (i for i, b in enumerate(banks) if b is not None and len(b) >= min_bank), None
    )
    if keep is None:
        raise ValueError(
            f"no pyramid level has {min_bank}+ usable patches; "
            "the furniture mask may be too aggressive for this source"
        )
    return pyramid[keep:], [b for b in banks[keep:] if b is not None]
