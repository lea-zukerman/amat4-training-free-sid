"""Failure gallery -- where the method breaks, kept rather than tuned away.

The task document requires this (L4/L7 deliverables, and rule 6: "Preserve
failure cases instead of tuning them away"). A single good-looking example says
nothing about when the method can be trusted; the failures define the boundary.

Sources are picked across the ranking, not from the top, so the gallery shows
what happens when the source violates the method's assumptions.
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
from sid.manifest import assert_not_hidden, load_manifest
from sid.patches import build_banks, usable_levels
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.sampler import SamplerConfig, sample
from sid.source import crop_status_bar, rank_sources

OUT = Path(__file__).parent / "outputs" / "failures"
WORK = 192
SEEDS = [0, 1]
CONFIG = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

manifest = load_manifest()
ranked = rank_sources()
print(f"{len(ranked)} eligible sources ranked\n")

# Spread across the ranking: the best, the middle, and the worst-ranked eligible
# sources. The ranking predicts suitability, so this also tests the ranking.
picks = [
    (0, "rank 1 (best)"),
    (len(ranked) // 4, f"rank {len(ranked) // 4}"),
    (len(ranked) // 2, f"rank {len(ranked) // 2}"),
    (3 * len(ranked) // 4, f"rank {3 * len(ranked) // 4}"),
    (len(ranked) - 1, f"rank {len(ranked)} (worst)"),
]

rows = []
for index, label in picks:
    entry = ranked[index]
    stem = entry["stem"]
    assert_not_hidden(stem, manifest)

    raw = crop_status_bar(load_image(stem))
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
        banks = build_banks(pyr, size=7, max_patches=10_000, n_components=16, exclude_pyramid=masks)
        pyr, banks = usable_levels(pyr, banks, 200)
        shapes = [lv.shape for lv in pyr]
        sigmas = detail_sigmas(pyr, sigma_max=0.5)

        started = time.perf_counter()
        samples = [sample(banks, shapes, seed=s, config=CONFIG, level_sigmas=sigmas) for s in SEEDS]
        elapsed = (time.perf_counter() - started) / len(SEEDS)
        failed = None
    except Exception as exc:  # a source the pipeline cannot handle is itself a result
        samples, elapsed, failed = [], 0.0, str(exc)

    row = {
        "stem": stem,
        "label": label,
        "source": source,
        "samples": samples,
        "score": entry["score"],
        "noise": entry["noise"],
        "homogeneity": entry["homogeneity"],
        "seconds": elapsed,
        "failed": failed,
    }
    if samples:
        row["fine"] = float(np.mean([s.std() for s in samples]) / source.std())
        row["coarse"] = float(
            np.mean([scale_contrast(s, 8.0) for s in samples]) / scale_contrast(source, 8.0)
        )
        row["copy"] = float(np.mean([copying_stats(s, source, 7)["copy_fraction"] for s in samples]))
        row["div"] = float(diversity_stats(samples)["mean_pairwise_rmse"])
        row["occ"] = float(np.mean([occupancy(s, source) for s in samples]))
    rows.append(row)

    status = failed or (
        f"fine {row['fine']:.2f}  coarse {row['coarse']:.2f}  "
        f"copy {row['copy']:.4f}  div {row['div']:.3f}  occ {row['occ']:.0f}/255"
    )
    print(f"{label:>22}  {stem}  {status}", flush=True)

# ------------------------------------------------------------------ figure
OUT.mkdir(parents=True, exist_ok=True)
n_cols = 1 + len(SEEDS)
fig, axes = plt.subplots(len(rows), n_cols, figsize=(4.1 * n_cols, 4.0 * len(rows)))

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
                f"{row['label']} — {row['stem']}\nSOURCE  (noise {row['noise']:.4f}, "
                f"uniformity {row['homogeneity']:.3f})",
                fontsize=9,
                loc="left",
            )
        else:
            caption = (
                f"seed {SEEDS[c - 1]}\nfine {row['fine']:.2f}  coarse {row['coarse']:.2f}  "
                f"occ {row['occ']:.0f}/255"
            )
            ax.set_title(caption, fontsize=9, loc="left")

fig.suptitle(
    "Failure gallery — synthetic electron microscopy across the source ranking\n"
    "Each row: one real source and two samples from it, jointly normalised per row.",
    fontsize=12,
)
fig.tight_layout(rect=(0, 0, 1, 0.97))
path = OUT / "failure_gallery.png"
fig.savefig(path, dpi=100, bbox_inches="tight", facecolor="white")
print(f"\nwrote {path}")

print(f"\n{'label':>22} {'score':>8} {'noise':>8} {'unif':>7} {'fine':>6} {'coarse':>7} {'occ':>6}")
for row in rows:
    if row["failed"]:
        print(f"{row['label']:>22} {row['score']:>8.4f}  FAILED: {row['failed'][:40]}")
    else:
        print(
            f"{row['label']:>22} {row['score']:>8.4f} {row['noise']:>8.4f} "
            f"{row['homogeneity']:>7.3f} {row['fine']:>6.2f} {row['coarse']:>7.2f} "
            f"{row['occ']:>6.0f}"
        )
