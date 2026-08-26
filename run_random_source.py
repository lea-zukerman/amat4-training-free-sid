"""What happens on a source picked at random, with no ranking at all?

The ranking exists because the method assumes the source is statistically
stationary. This drops that safeguard and draws uniformly from the eligible
pool, which is what a user would get by just grabbing an image.

Only the hidden-test guard is kept -- that one is not a quality choice.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.display import occupancy
from sid.evaluate import copying_stats, diversity_stats, scale_contrast
from sid.furniture import furniture_mask, mask_pyramid
from sid.manifest import eligible_sources, load_manifest
from sid.patches import build_banks, usable_levels
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.source import crop_status_bar, score_image
from sid.sampler import SamplerConfig, sample

OUT = Path(__file__).parent / "outputs" / "random"
WORK = 192
SEEDS = [0, 1]
N_SOURCES = int(sys.argv[1]) if len(sys.argv) > 1 else 5
DRAW_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20260824

CONFIG = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

manifest = load_manifest()
pool = eligible_sources(manifest)  # train split, no hidden DOI -- that guard stays
rng = np.random.default_rng(DRAW_SEED)
picks = sorted(rng.choice(pool, size=N_SOURCES, replace=False))

print(f"drawing {N_SOURCES} sources uniformly from {len(pool)} eligible (seed {DRAW_SEED})")
print("no ranking, no quality filter -- just whatever comes up\n")

rows = []
for stem in picks:
    raw = crop_status_bar(load_image(stem))
    quality = score_image(raw)
    mask_full = furniture_mask(raw)
    side = min(raw.shape)
    top, left = (raw.shape[0] - side) // 2, (raw.shape[1] - side) // 2
    source = resize(raw[top : top + side, left : left + side], (WORK, WORK))
    smask = (
        resize(mask_full[top : top + side, left : left + side].astype(np.float32), (WORK, WORK))
        > 0
    )

    try:
        pyr = build_pyramid(source, factor=0.75, min_size=32)
        masks = mask_pyramid(smask, [lv.shape for lv in pyr])
        banks = build_banks(
            pyr, size=7, max_patches=10_000, n_components=16, exclude_pyramid=masks
        )
        pyr, banks = usable_levels(pyr, banks, 200)
        shapes = [lv.shape for lv in pyr]
        sigmas = detail_sigmas(pyr, sigma_max=0.5)

        started = time.perf_counter()
        samples = [
            sample(banks, shapes, seed=s, config=CONFIG, level_sigmas=sigmas) for s in SEEDS
        ]
        elapsed = (time.perf_counter() - started) / len(SEEDS)
        error = None
    except Exception as exc:
        samples, elapsed, error = [], 0.0, str(exc)

    row = {"stem": stem, "source": source, "samples": samples, "error": error, "seconds": elapsed,
           "uniformity": quality["homogeneity"], "noise": quality["noise"]}
    if samples:
        row["copy"] = float(
            np.mean([copying_stats(s, source, 7)["copy_fraction"] for s in samples])
        )
        row["div"] = float(diversity_stats(samples)["mean_pairwise_rmse"])
        row["fine"] = float(np.mean([s.std() for s in samples]) / source.std())
        row["coarse"] = float(
            np.mean([scale_contrast(s, 8.0) for s in samples]) / scale_contrast(source, 8.0)
        )
        row["occ"] = float(np.mean([occupancy(s, source) for s in samples]))
    rows.append(row)

    if error:
        print(f"  {stem}  FAILED: {error[:60]}", flush=True)
    else:
        verdict = "COPYING" if row["copy"] > 0.05 else "generating"
        print(
            f"  {stem}  copy {row['copy']:.4f}  div {row['div']:.3f}  "
            f"fine {row['fine']:.2f}  unif {row['uniformity']:.3f}  -> {verdict}",
            flush=True,
        )

# ------------------------------------------------------------------ figure
OUT.mkdir(parents=True, exist_ok=True)
n_cols = 1 + len(SEEDS)
fig, axes = plt.subplots(len(rows), n_cols, figsize=(4.1 * n_cols, 4.0 * len(rows)))
axes = np.atleast_2d(axes)

for r, row in enumerate(rows):
    images = [row["source"], *row["samples"]]
    stack = np.concatenate([im.ravel() for im in images])
    vmin, vmax = np.percentile(stack, [1, 99])

    for c in range(n_cols):
        ax = axes[r, c]
        ax.axis("off")
        if c >= len(images):
            ax.text(0.5, 0.5, "generation failed", ha="center", va="center", fontsize=11)
            continue
        ax.imshow(images[c], cmap="gray", vmin=vmin, vmax=vmax)
        if c == 0:
            ax.set_title(
                f"{row['stem']}  SOURCE\nuniformity {row['uniformity']:.3f}", fontsize=9, loc="left"
            )
        else:
            verdict = "COPYING" if row["copy"] > 0.05 else "generating"
            ax.set_title(
                f"seed {SEEDS[c - 1]}  [{verdict}]\ncopy {row['copy']:.3f}  "
                f"div {row['div']:.3f}  fine {row['fine']:.2f}",
                fontsize=9,
                loc="left",
            )

fig.suptitle(
    f"Random sources — {N_SOURCES} drawn uniformly from {len(pool)} eligible, no ranking\n"
    "Synthetic electron microscopy. Each row jointly normalised.",
    fontsize=12,
)
fig.tight_layout(rect=(0, 0, 1, 0.97))
# Seed-stamped: a fixed filename let one draw silently overwrite another's figure
# while the surrounding text still described the first, which is how this project
# came to report "5 of 5 copied" beside a figure showing 1 of 5.
path = OUT / f"random_sources_seed{DRAW_SEED}.png"
fig.savefig(path, dpi=100, bbox_inches="tight", facecolor="white")

ok = [r for r in rows if not r["error"]]
copying = [r for r in ok if r["copy"] > 0.05]
print(f"\n{'=' * 66}")
print(f"  generating (copy <= 0.05): {len(ok) - len(copying)} / {len(ok)}")
print(f"  COPYING    (copy >  0.05): {len(copying)} / {len(ok)}")
if ok:
    print(f"  median copy_fraction: {np.median([r['copy'] for r in ok]):.4f}")
print(f"\nwrote {path}")
