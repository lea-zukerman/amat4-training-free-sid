"""End-to-end driver: source -> banks -> samples -> evaluation -> synthetic set."""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .data import DEFAULT_ROOT, load_image
from .evaluate import evaluate_set
from .manifest import assert_not_hidden, load_manifest
from .patches import build_banks
from .pyramid import build_pyramid, detail_sigmas, resize
from .sampler import SamplerConfig, sample
from .source import crop_status_bar

OUTPUT_ROOT = Path(r"C:\Users\USER\amat4-project\outputs")


def save_png(img: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)
    return path


def prepare_source(
    stem: str, working_size: int = 256, root: Path = DEFAULT_ROOT, allow_hidden: bool = False
) -> np.ndarray:
    """Load, strip the status bar, and centre-crop to a square working resolution.

    Refuses hidden-test images and their DOI siblings by default. This is the
    single chokepoint every generator source passes through, so guarding it here
    means no patch bank can be built from hidden data by accident -- which has
    already happened once in this project.
    """
    if not allow_hidden:
        assert_not_hidden(stem, load_manifest(root))
    img = crop_status_bar(load_image(stem, root))
    side = min(img.shape)
    top = (img.shape[0] - side) // 2
    left = (img.shape[1] - side) // 2
    square = img[top : top + side, left : left + side]
    return resize(square, (working_size, working_size))


def build_model(
    source: np.ndarray,
    patch_size: int = 7,
    factor: float = 0.75,
    max_patches: int = 10_000,
    n_components: int | None = 16,
    sigma_max: float = 0.5,
):
    """Cut the source into multiscale patch banks. This is the entire 'training'.

    Returns (banks, shapes, level_sigmas). `level_sigmas` is read off the source
    pyramid rather than assumed, so each level's noise budget matches the amount
    of detail that level has to invent.
    """
    pyramid = build_pyramid(source, factor=factor, min_size=32)
    banks = build_banks(pyramid, size=patch_size, max_patches=max_patches, n_components=n_components)
    return banks, [level.shape for level in pyramid], detail_sigmas(pyramid, sigma_max)


def generate(
    source: np.ndarray,
    seeds: list[int],
    patch_size: int = 7,
    factor: float = 0.75,
    config: SamplerConfig | None = None,
    max_patches: int = 10_000,
) -> list[np.ndarray]:
    """Build the multiscale banks once, then draw one sample per seed."""
    config = config or SamplerConfig()
    banks, shapes, sigmas = build_model(
        source, patch_size, factor, max_patches, sigma_max=config.sigma_max
    )
    return [sample(banks, shapes, seed=s, config=config, level_sigmas=sigmas) for s in seeds]


def sweep(source: np.ndarray, grid: dict, seeds: list[int], out_dir: Path) -> list[dict]:
    """Grid-search settings, scoring each with the full evaluation panel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(grid)
    rows = []

    for values in itertools.product(*(grid[k] for k in keys)):
        settings = dict(zip(keys, values))
        patch_size = settings.pop("patch_size", 7)
        factor = settings.pop("factor", 0.75)
        config = replace(SamplerConfig(), **settings)

        started = time.perf_counter()
        samples = generate(source, seeds, patch_size=patch_size, factor=factor, config=config)
        elapsed = time.perf_counter() - started

        metrics = evaluate_set(samples, source, patch_size=patch_size)
        row = {
            "patch_size": patch_size,
            "factor": factor,
            **settings,
            **metrics,
            "seconds_per_sample": elapsed / len(seeds),
        }
        rows.append(row)

        tag = f"p{patch_size}_f{factor}_" + "_".join(f"{k}{v}" for k, v in settings.items())
        for seed, img in zip(seeds, samples):
            save_png(img, out_dir / f"{tag}_seed{seed}.png")
        print(
            f"{tag}: {elapsed / len(seeds):5.1f}s/sample  "
            f"copy={metrics['copy_fraction']:.3f}  div={metrics['mean_pairwise_rmse']:.3f}  "
            f"fine={metrics['contrast_blur0_ratio']:.2f}  "
            f"coarse={metrics['contrast_blur8_ratio']:.2f}",
            flush=True,
        )

    (out_dir / "sweep.json").write_text(json.dumps(rows, indent=2))
    return rows


def choose_best(
    rows: list[dict],
    max_copy: float = 0.05,
    min_diversity: float = 0.05,
    scale_tolerance: float = 0.35,
) -> dict:
    """Closest match on histogram and gradients, subject to hard constraints.

    The constraints exist because the distances alone can be gamed: a sampler
    that copies the source scores a perfect histogram, and one that emits speckle
    can match the pixel-scale statistics while having no large-scale structure at
    all. Copying, diversity, and the multi-scale contrast ratios rule those out.
    """
    viable = [
        r
        for r in rows
        if r["copy_fraction"] <= max_copy
        and r["mean_pairwise_rmse"] >= min_diversity
        and all(
            abs(r[f"contrast_blur{b:g}_ratio"] - 1.0) <= scale_tolerance for b in (0.0, 2.0, 4.0, 8.0)
        )
    ]
    if not viable:
        raise ValueError(
            "no setting satisfied the copying, diversity, and scale constraints; "
            "widen the grid (try larger headroom for contrast, smaller for layout)"
        )
    return min(viable, key=lambda r: r["hist_wasserstein"] + r["grad_wasserstein"])


def generate_set(
    source: np.ndarray,
    n: int,
    out_dir: Path,
    patch_size: int = 7,
    factor: float = 0.75,
    config: SamplerConfig | None = None,
    first_seed: int = 0,
) -> list[Path]:
    """Produce the final synthetic electron-microscopy set, one PNG per seed."""
    config = config or SamplerConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(first_seed, first_seed + n))

    banks, shapes, sigmas = build_model(
        source, patch_size, factor, sigma_max=config.sigma_max
    )
    paths = []
    started = time.perf_counter()
    for seed in seeds:
        img = sample(banks, shapes, seed=seed, config=config, level_sigmas=sigmas)
        paths.append(save_png(img, out_dir / f"synth_{seed:04d}.png"))
        print(f"  seed {seed:>4}  ({time.perf_counter() - started:6.1f}s elapsed)", flush=True)

    (out_dir / "settings.json").write_text(
        json.dumps(
            {"patch_size": patch_size, "factor": factor, "n": n, **asdict(config)}, indent=2
        )
    )
    return paths
