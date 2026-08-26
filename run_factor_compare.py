"""Should the pyramid factor change from 0.75 to 0.5? A paired comparison.

The L5 ablation suggested factor=0.5 might be better -- it won on fine contrast,
copying and runtime, and lost 0.05 of coarse contrast. That was 4 sources at one
seed per configuration, which is not enough to switch a shipped default on. This
project has corrected four claims built on small samples in a single day, so the
comparison gets run properly before anything changes.

    python run_factor_compare.py            # 10 sources x 3 seeds
    python run_factor_compare.py 12 4

Two things this does that a mean over sources does not:

  * **Paired counts.** Every factor is run on the same sources with the same
    seeds, so the question "how many sources does 0.5 win on" is answerable and is
    far more informative than a mean that one outlier can carry.
  * **Particle geometry.** The failing gate is shape. Contrast ratios say nothing
    about whether a rod is a rod, so length and aspect are measured against the
    source directly.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_shape_scale import particle_shape
from sid.evaluate import copying_stats, diversity_stats, scale_contrast
from sid.furniture import furniture_mask, mask_pyramid
from sid.patches import build_banks
from sid.pipeline import prepare_source
from sid.pyramid import build_pyramid, detail_sigmas
from sid.sampler import SamplerConfig, sample
from sid.source import rank_sources

OUT = Path(__file__).parent / "outputs" / "factor_compare"
WORK = 192
PATCH = 7
FACTORS = [0.50, 0.60, 0.75]
SHIPPED = 0.75
CONFIG = dict(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

n_sources = int(sys.argv[1]) if len(sys.argv) > 1 else 10
n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SEEDS = list(range(n_seeds))

stems = [r["stem"] for r in rank_sources()[:n_sources]]
print(f"{len(stems)} sources x {len(FACTORS)} factors x {len(SEEDS)} seeds\n", flush=True)

rows = []
started_all = time.perf_counter()
for i, stem in enumerate(stems, 1):
    source = prepare_source(stem, working_size=WORK)
    src_n, src_len, src_asp = particle_shape(source)
    src_asp = src_len / max(src_asp, 1e-6)

    print(f"[{i}/{len(stems)}] {stem}   source particles {src_n}, length {src_len:.1f}",
          flush=True)

    for factor in FACTORS:
        pyramid = build_pyramid(source, factor=factor, min_size=32)
        masks = mask_pyramid(furniture_mask(source), [lv.shape for lv in pyramid])
        banks = build_banks(
            pyramid, size=PATCH, max_patches=10_000, n_components=16, exclude_pyramid=masks
        )
        sigmas = detail_sigmas(pyramid, sigma_max=0.5)
        shapes = [lv.shape for lv in pyramid]

        started = time.perf_counter()
        samples = [
            sample(banks, shapes, seed=s, config=SamplerConfig(**CONFIG), level_sigmas=sigmas)
            for s in SEEDS
        ]
        seconds = (time.perf_counter() - started) / len(SEEDS)

        shape_stats = [particle_shape(s) for s in samples]
        got_len = float(np.mean([m[1] for m in shape_stats if m[0]])) if any(
            m[0] for m in shape_stats
        ) else float("nan")

        rows.append(
            {
                "stem": stem,
                "factor": factor,
                "levels": len(pyramid),
                "coarsest": shapes[0][0],
                "seconds_per_sample": round(seconds, 2),
                "fine": round(float(np.mean([s.std() for s in samples])) / float(source.std()), 4),
                "coarse": round(
                    float(np.mean([scale_contrast(s, 8.0) for s in samples]))
                    / scale_contrast(source, 8.0),
                    4,
                ),
                "copy_fraction": round(
                    float(np.mean([copying_stats(s, source, PATCH)["copy_fraction"] for s in samples])),
                    4,
                ),
                "diversity": round(float(diversity_stats(samples)["mean_pairwise_rmse"]), 4),
                # How far the generated particles are from the source's, in length.
                "length_error": round(abs(got_len - src_len) / src_len, 4)
                if got_len == got_len
                else "",
            }
        )
        r = rows[-1]
        print(f"      factor {factor}  {r['levels']} levels, coarsest {r['coarsest']}px  "
              f"{r['seconds_per_sample']:>5.1f}s  fine {r['fine']:.2f}  coarse {r['coarse']:.2f}  "
              f"copy {r['copy_fraction']:.4f}  len err {r['length_error']}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
csv_path = OUT / "factor_compare.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def get(stem, factor, key):
    return next(r[key] for r in rows if r["stem"] == stem and r["factor"] == factor)


print(f"\n{'=' * 74}")
print(f"MEANS over {len(stems)} sources\n")
print(f"{'factor':>7} {'levels':>7} {'coarsest':>9} {'s/sample':>9} {'fine':>6} {'coarse':>7} "
      f"{'copy':>7} {'div':>6} {'len err':>8}")
for factor in FACTORS:
    sel = [r for r in rows if r["factor"] == factor]
    errs = [r["length_error"] for r in sel if r["length_error"] != ""]
    print(f"{factor:>7} {np.mean([r['levels'] for r in sel]):>7.1f} "
          f"{np.mean([r['coarsest'] for r in sel]):>8.0f}px "
          f"{np.mean([r['seconds_per_sample'] for r in sel]):>9.1f} "
          f"{np.mean([r['fine'] for r in sel]):>6.2f} "
          f"{np.mean([r['coarse'] for r in sel]):>7.2f} "
          f"{np.mean([r['copy_fraction'] for r in sel]):>7.4f} "
          f"{np.mean([r['diversity'] for r in sel]):>6.3f} "
          f"{(np.mean(errs) if errs else float('nan')):>8.1%}")

print(f"\nPAIRED against the shipped factor {SHIPPED}, per source\n")
print(f"{'factor':>7} " + " ".join(f"{k:>16}" for k in ("fine", "coarse", "copy (lower)", "faster")))
for factor in FACTORS:
    if factor == SHIPPED:
        continue
    cells = []
    for key, better_is_higher in (("fine", True), ("coarse", True),
                                  ("copy_fraction", False), ("seconds_per_sample", False)):
        wins = sum(
            (get(s, factor, key) > get(s, SHIPPED, key)) == better_is_higher
            for s in stems
        )
        cells.append(f"{wins}/{len(stems)}")
    print(f"{factor:>7} " + " ".join(f"{c:>16}" for c in cells))

print(f"\nelapsed {time.perf_counter() - started_all:.0f}s")
print(f"wrote {csv_path}")
