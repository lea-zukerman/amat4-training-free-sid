"""Does source quality actually predict copying? Measured over many sources.

Two random draws of five gave opposite answers -- the first had 5/5 copying
(median 0.88), the second 4/5 generating (median 0.001). Five samples is far too
few to support either conclusion, so this measures the distribution properly and
tests whether the ranking's `uniformity` score predicts the outcome.

Reports Spearman correlation, because the claim is monotonic ("less uniform ->
more copying"), not linear.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.evaluate import copying_stats, diversity_stats, scale_contrast
from sid.furniture import furniture_mask, mask_pyramid
from sid.manifest import eligible_sources, load_manifest
from sid.patches import build_banks, usable_levels
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.sampler import SamplerConfig, sample
from sid.source import crop_status_bar, score_image

OUT = Path(__file__).parent / "outputs" / "copying_study"
WORK = 192
SEEDS = [0, 1]
COPY_THRESHOLD = 0.05
CONFIG = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

n_sources = int(sys.argv[1]) if len(sys.argv) > 1 else 40
draw_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20260825

pool = eligible_sources(load_manifest())
rng = np.random.default_rng(draw_seed)
picks = sorted(rng.choice(pool, size=min(n_sources, len(pool)), replace=False))

print(f"{len(picks)} sources drawn from {len(pool)} eligible (seed {draw_seed})")
print(f"copying threshold: copy_fraction > {COPY_THRESHOLD}\n", flush=True)

rows = []
started_all = time.perf_counter()
for i, stem in enumerate(picks, 1):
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
        samples = [
            sample(banks, shapes, seed=s, config=CONFIG, level_sigmas=sigmas) for s in SEEDS
        ]

        row = {
            "stem": stem,
            "score": quality["score"],
            "uniformity": quality["homogeneity"],
            "noise": quality["noise"],
            "structure": quality["structure"],
            "contrast": quality["contrast"],
            "bank_total": int(sum(len(b) for b in banks)),
            "levels": len(banks),
            "copy": float(
                np.mean([copying_stats(s, source, 7)["copy_fraction"] for s in samples])
            ),
            "coverage": float(
                np.mean([copying_stats(s, source, 7)["coverage"] for s in samples])
            ),
            "div": float(diversity_stats(samples)["mean_pairwise_rmse"]),
            "fine": float(np.mean([s.std() for s in samples]) / source.std()),
            "coarse": float(
                np.mean([scale_contrast(s, 8.0) for s in samples]) / scale_contrast(source, 8.0)
            ),
            "error": None,
        }
    except Exception as exc:
        row = {"stem": stem, "error": str(exc), "copy": None,
               "uniformity": quality["homogeneity"], "score": quality["score"]}

    rows.append(row)
    if row["error"]:
        print(f"[{i:>3}/{len(picks)}] {stem}  FAILED: {row['error'][:50]}", flush=True)
    else:
        verdict = "COPYING" if row["copy"] > COPY_THRESHOLD else "generating"
        print(
            f"[{i:>3}/{len(picks)}] {stem}  copy {row['copy']:.4f}  unif {row['uniformity']:.3f}  "
            f"bank {row['bank_total']:>6,}  {verdict}",
            flush=True,
        )

ok = [r for r in rows if not r["error"]]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "study.csv", "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(ok[0]))
    writer.writeheader()
    writer.writerows(ok)

copy_values = np.array([r["copy"] for r in ok])
copying = copy_values > COPY_THRESHOLD

print(f"\n{'=' * 70}")
print(f"  n = {len(ok)} sources, {time.perf_counter() - started_all:.0f}s total")
print(f"  generating: {(~copying).sum()} ({100 * (~copying).mean():.0f}%)")
print(f"  COPYING:    {copying.sum()} ({100 * copying.mean():.0f}%)")
print(f"  copy_fraction: median {np.median(copy_values):.4f}, "
      f"mean {copy_values.mean():.4f}")
print(f"  quartiles: {np.percentile(copy_values, [25, 50, 75]).round(4).tolist()}")

print(f"\n  does the ranking predict copying?")
predictors = {}
for key in ("uniformity", "score", "noise", "structure", "contrast", "bank_total", "div"):
    values = np.array([r[key] for r in ok], dtype=float)
    rho, p = spearmanr(values, copy_values)
    predictors[key] = {"spearman_rho": float(rho), "p_value": float(p)}
    flag = "  <-- predictive" if p < 0.05 and abs(rho) > 0.3 else ""
    print(f"    {key:>12}  rho {rho:+.3f}   p {p:.4f}{flag}")

summary = {
    "n_sources": len(ok),
    "draw_seed": draw_seed,
    "copy_threshold": COPY_THRESHOLD,
    "generating_fraction": float((~copying).mean()),
    "copy_median": float(np.median(copy_values)),
    "copy_quartiles": np.percentile(copy_values, [25, 50, 75]).tolist(),
    "predictors": predictors,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

axes[0].hist(copy_values, bins=20, color="#4a6fa5", edgecolor="white")
axes[0].axvline(COPY_THRESHOLD, color="crimson", ls="--", label=f"threshold {COPY_THRESHOLD}")
axes[0].set_xlabel("copy_fraction")
axes[0].set_ylabel("sources")
axes[0].set_title(f"Copying across {len(ok)} random sources")
axes[0].legend()

axes[1].scatter([r["uniformity"] for r in ok], copy_values, c="#4a6fa5", alpha=0.75)
axes[1].axhline(COPY_THRESHOLD, color="crimson", ls="--")
axes[1].set_xlabel("non-uniformity (higher = less stationary)")
axes[1].set_ylabel("copy_fraction")
rho = predictors["uniformity"]["spearman_rho"]
axes[1].set_title(f"Does non-uniformity predict copying?\nSpearman rho = {rho:+.3f}")

axes[2].scatter([r["bank_total"] for r in ok], copy_values, c="#4a6fa5", alpha=0.75)
axes[2].axhline(COPY_THRESHOLD, color="crimson", ls="--")
axes[2].set_xscale("log")
axes[2].set_xlabel("total patches in bank (log)")
axes[2].set_ylabel("copy_fraction")
rho_b = predictors["bank_total"]["spearman_rho"]
axes[2].set_title(f"Does bank size predict copying?\nSpearman rho = {rho_b:+.3f}")

for ax in axes:
    ax.grid(alpha=0.3)
fig.suptitle(
    "When does training-free single-image generation copy instead of generate?\n"
    "Synthetic electron microscopy, sources drawn at random with no quality filter",
    fontsize=12,
)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "copying_study.png", dpi=110, bbox_inches="tight", facecolor="white")
print(f"\n  wrote {OUT / 'copying_study.png'}")
print(f"  wrote {OUT / 'study.csv'}")
