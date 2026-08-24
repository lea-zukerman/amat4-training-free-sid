"""Coarse-to-fine DDIM sampling driven by the closed-form patch denoiser.

The generative direction is the only one ever executed. The forward (noising)
process exists solely on paper, as the derivation that turns the patch bank into
the denoiser in `sid.denoiser`; no image is ever noised to produce it.

Sampling starts from pure noise at the coarsest scale, so no information about
any real image survives into the result -- that is precisely why different seeds
diverge into different layouts rather than variations of one picture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .denoiser import denoise_image
from .patches import PatchBank, gaussian_window
from .pyramid import resize


@dataclass
class SamplerConfig:
    sigma_max: float = 0.5  # starting noise at the coarsest level
    steps_per_level: int = 12
    headroom: float = 2.0  # start each finer level at headroom x its detail sigma
    floor_ratio: float = 0.1  # and end it at floor_ratio x its starting sigma
    stride: int = 2  # query-grid stride; the dominant speed/quality knob
    topk: int = 16
    eta: float = 0.0  # 0 = deterministic DDIM, >0 injects noise each step
    window_sigma: float | None = 0.25  # centre-peaked aggregation; None = uniform
    fine_headroom: float | None = None  # extra budget for the finest level; None = same as the rest


def sigma_schedule(sigma_max: float, sigma_min: float, steps: int) -> np.ndarray:
    """Geometrically spaced noise levels, descending."""
    return np.geomspace(sigma_max, sigma_min, steps).astype(np.float32)


def sample(
    banks: list[PatchBank],
    shapes: list[tuple[int, int]],
    seed: int,
    config: SamplerConfig = SamplerConfig(),
    level_sigmas: np.ndarray | None = None,
) -> np.ndarray:
    """Draw one synthetic image from the multiscale patch prior.

    `level_sigmas` is the per-level starting noise, normally `detail_sigmas` of the
    source pyramid so that each level's budget matches the detail it must invent.
    Falling back to a flat `sigma_max` everywhere is only sensible for tests.
    """
    if len(banks) != len(shapes):
        raise ValueError(f"got {len(banks)} banks but {len(shapes)} shapes")
    if level_sigmas is None:
        level_sigmas = np.full(len(banks), config.sigma_max, dtype=np.float32)
    if len(level_sigmas) != len(banks):
        raise ValueError(f"got {len(level_sigmas)} level sigmas but {len(banks)} banks")

    rng = np.random.default_rng(seed)
    x = np.empty(0, dtype=np.float32)
    window = (
        None
        if config.window_sigma is None
        else gaussian_window(banks[0].size, config.window_sigma)
    )

    for level, (bank, shape) in enumerate(zip(banks, shapes)):
        sigma_start = float(level_sigmas[level])
        if level > 0:
            # The finest level can be given its own, larger budget. Some
            # structure exists only at full resolution -- straight rods measure
            # 0.60 orientation coherence at 192x192 but 0.28 at 61x61, so the
            # coarse levels cannot decide their alignment and hand up a curved
            # layout. With only its detail-sized budget the fine level can fill
            # texture but not correct that geometry; extra budget lets it.
            is_finest = level == len(banks) - 1
            headroom = (
                config.fine_headroom
                if is_finest and config.fine_headroom is not None
                else config.headroom
            )
            sigma_start *= headroom

        if level == 0:
            # Pure noise: the coarse layout is invented here, not copied.
            x = (0.5 + sigma_start * rng.normal(size=shape)).astype(np.float32)
        else:
            # Carry the settled layout upward and re-noise only enough to let this
            # level add its own detail. Re-noising back to sigma_max would erase
            # everything the coarser levels decided.
            x = resize(x, shape)
            x = (x + sigma_start * rng.normal(size=shape)).astype(np.float32)

        sigmas = sigma_schedule(
            sigma_start, sigma_start * config.floor_ratio, config.steps_per_level
        )
        for step, sigma in enumerate(sigmas):
            x_hat = denoise_image(x, bank, float(sigma), config.stride, config.topk, window)

            is_last = step == len(sigmas) - 1
            sigma_next = 0.0 if is_last else float(sigmas[step + 1])

            # DDIM update: step toward the denoised estimate, keeping the residual
            # direction rescaled to the next noise level.
            x = x_hat + sigma_next * ((x - x_hat) / sigma)

            if config.eta > 0.0 and not is_last:
                x = x + config.eta * sigma_next * rng.normal(size=x.shape).astype(np.float32)

    return np.clip(x, 0.0, 1.0).astype(np.float32)
