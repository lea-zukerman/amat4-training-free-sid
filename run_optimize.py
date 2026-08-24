"""Optimisation sweep, driven by what the failing gates actually say.

The full pipeline passes copying and diversity but fails both contrast gates
(fine 0.61, coarse 0.59): local texture is right, global shape is not. On the
source used here the particles are straight rods, and the samples turn them into
curved worms.

Two hypotheses, both testable in one factor each:

* **Patch size.** A 40-px rod does not fit in a 7x7 patch, which sees only "grey
  band" with no orientation. The team lead's selected A3 baseline uses k=15.
* **Reverse steps.** Their strongest causal evidence is T: A2 and A3 differ only
  in step count and A3 improved gradient retention. They recommend T=5 next.

N_eff is recorded per configuration because it measures the mechanism directly:
how many source patches each estimate averages over.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.denoiser import effective_support
from sid.display import panel
from sid.evaluate import evaluate_set, scale_contrast
from sid.furniture import furniture_mask, mask_pyramid
from sid.manifest import assert_not_hidden, load_manifest
from sid.patches import build_banks, extract_patches, usable_levels
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.sampler import SamplerConfig, sample
from sid.source import crop_status_bar, rank_sources

OUT = Path(__file__).parent / "outputs" / "optimize"
WORK = 192
MIN_BANK = 200
SEEDS = [0, 1, 2]

stem = sys.argv[1] if len(sys.argv) > 1 else rank_sources()[0]["stem"]
assert_not_hidden(stem, load_manifest())

raw = crop_status_bar(load_image(stem))
mask_full = furniture_mask(raw)
side = min(raw.shape)
top, left = (raw.shape[0] - side) // 2, (raw.shape[1] - side) // 2
source = resize(raw[top : top + side, left : left + side], (WORK, WORK))
source_mask = (
    resize(mask_full[top : top + side, left : left + side].astype(np.float32), (WORK, WORK)) > 0
)
print(f"source {stem}  std {source.std():.4f}\n")


def build(patch_size: int, factor: float):
    pyr = build_pyramid(source, factor=factor, min_size=32)
    masks = mask_pyramid(source_mask, [lv.shape for lv in pyr])
    banks = build_banks(
        pyr, size=patch_size, max_patches=10_000, n_components=16, exclude_pyramid=masks
    )
    pyr, banks = usable_levels(pyr, banks, MIN_BANK)
    return banks, [lv.shape for lv in pyr], detail_sigmas(pyr, sigma_max=0.5)


GRID = {
    "patch_size": [7, 11, 15],
    "steps_per_level": [8, 16],
    "topk": [4],
}

rows = []
header = (
    f"{'k':>3} {'T':>3} {'topk':>5} {'sec':>6} {'fine':>6} {'coarse':>7} "
    f"{'copy':>6} {'div':>6} {'N_eff':>7}"
)
print(header)
print("-" * len(header))

best_samples: dict[str, list] = {}
for values in itertools.product(*GRID.values()):
    settings = dict(zip(GRID, values))
    banks, shapes, sigmas = build(settings["patch_size"], 0.75)
    config = SamplerConfig(
        steps_per_level=settings["steps_per_level"],
        stride=3,
        topk=settings["topk"],
        headroom=3.0,
        window_sigma=0.15,
    )

    started = time.perf_counter()
    samples = [sample(banks, shapes, seed=s, config=config, level_sigmas=sigmas) for s in SEEDS]
    elapsed = (time.perf_counter() - started) / len(SEEDS)

    metrics = evaluate_set(samples, source, patch_size=settings["patch_size"])
    queries = extract_patches(source, settings["patch_size"], 3)
    neff = float(np.median(effective_support(queries, banks[-1], 0.5, topk=settings["topk"])))

    row = {**settings, **metrics, "seconds": elapsed, "n_eff_high_sigma": neff}
    rows.append(row)
    tag = f"k{settings['patch_size']}_T{settings['steps_per_level']}_top{settings['topk']}"
    best_samples[tag] = samples

    print(
        f"{settings['patch_size']:>3} {settings['steps_per_level']:>3} {settings['topk']:>5} "
        f"{elapsed:>5.1f}s {metrics['contrast_blur0_ratio']:>6.2f} "
        f"{metrics['contrast_blur8_ratio']:>7.2f} {metrics['copy_fraction']:>6.3f} "
        f"{metrics['mean_pairwise_rmse']:>6.3f} {neff:>7.2f}",
        flush=True,
    )

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "sweep.json").write_text(json.dumps(rows, indent=2, default=float))


def scale_error(row):
    return sum(abs(row[f"contrast_blur{b:g}_ratio"] - 1.0) for b in (0.0, 2.0, 4.0, 8.0))


viable = [r for r in rows if r["copy_fraction"] < 0.05 and r["mean_pairwise_rmse"] > 0.05]
best = min(viable, key=scale_error)
print(f"\nBEST by scale match (copying and diversity constrained):")
for key in ("patch_size", "steps_per_level", "topk"):
    print(f"  {key:>18} = {best[key]}")
for b in (0.0, 2.0, 4.0, 8.0):
    print(f"  {f'contrast blur{b:g}':>18} = {best[f'contrast_blur{b:g}_ratio']:.2f}")
print(f"  {'seconds/sample':>18} = {best['seconds']:.1f}")
(OUT / "best.json").write_text(json.dumps(best, indent=2, default=float))

tag = f"k{best['patch_size']}_T{best['steps_per_level']}_top{best['topk']}"
panel(
    source,
    best_samples[tag][:3],
    OUT / "best_panel.png",
    title=f"Optimised — {tag} — synthetic electron microscopy from one source",
)
print(f"\nwrote {OUT / 'best_panel.png'}")
