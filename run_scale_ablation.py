"""How many pyramid scales does the method need? The L5 ablation.

The document asks for a "3-scale / 4-scale ablation" and it was never run. It
matters beyond bookkeeping: this pipeline uses 7 levels and the team lead's
configuration uses 2, which STATUS.md already names as the likeliest reason their
step-count result did not transfer here. That has been a guess. This measures it.

`factor` is the knob a user would actually turn, but it confounds two things --
how many levels there are, and how far apart they sit. Reported as two arms so
the confound is visible rather than buried:

  A. vary factor       0.50 / 0.60 / 0.75   (count AND ratio change together)
  B. fix factor 0.75, keep only the finest N levels
                       2 / 3 / 5 / 7        (only the count changes)

Arm B truncates from the coarse end, so sampling starts at a finer scale. The
first surviving level then has to start from pure noise, and its detail sigma is
not the right budget for that -- `detail_sigmas` gives level 0 `sigma_max`
precisely because nothing sits below it. The truncated schedule is repaired the
same way, or arm B would measure a broken noise schedule instead of scale count.

    python run_scale_ablation.py            # 4 top-ranked sources
    python run_scale_ablation.py 8
    python run_scale_ablation.py f32c7bd62b
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.evaluate import copying_stats, diversity_stats, scale_contrast
from sid.furniture import furniture_mask, mask_pyramid
from sid.patches import build_banks
from sid.pipeline import prepare_source
from sid.pyramid import build_pyramid, detail_sigmas
from sid.sampler import SamplerConfig, sample
from sid.source import rank_sources

OUT = Path(__file__).parent / "outputs" / "scale_ablation"
WORK = 192
PATCH = 7
SEEDS = [0, 1]
SIGMA_MAX = 0.5
CONFIG = dict(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

FACTORS = [0.50, 0.60, 0.75]
LEVEL_COUNTS = [2, 3, 5, 7]


def model(source: np.ndarray, factor: float):
    pyramid = build_pyramid(source, factor=factor, min_size=32)
    masks = mask_pyramid(furniture_mask(source), [lv.shape for lv in pyramid])
    banks = build_banks(
        pyramid, size=PATCH, max_patches=10_000, n_components=16, exclude_pyramid=masks
    )
    sigmas = detail_sigmas(pyramid, sigma_max=SIGMA_MAX)
    return pyramid, banks, sigmas


def score(samples: list[np.ndarray], source: np.ndarray) -> dict:
    return {
        "fine": round(float(np.mean([s.std() for s in samples])) / float(source.std()), 4),
        "coarse": round(
            float(np.mean([scale_contrast(s, 8.0) for s in samples]))
            / scale_contrast(source, 8.0),
            4,
        ),
        "copy_fraction": round(
            float(np.mean([copying_stats(s, source, PATCH)["copy_fraction"] for s in samples])), 4
        ),
        "diversity": round(float(diversity_stats(samples)["mean_pairwise_rmse"]), 4),
    }


def run(banks, shapes, sigmas, source) -> dict:
    config = SamplerConfig(**CONFIG)
    started = time.perf_counter()
    samples = [
        sample(banks, shapes, seed=s, config=config, level_sigmas=sigmas) for s in SEEDS
    ]
    out = score(samples, source)
    out["seconds_per_sample"] = round((time.perf_counter() - started) / len(SEEDS), 2)
    return out


args = sys.argv[1:]
if not args:
    stems = [r["stem"] for r in rank_sources()[:4]]
elif len(args) == 1 and args[0].isdigit():
    stems = [r["stem"] for r in rank_sources()[: int(args[0])]]
else:
    stems = args

rows = []
for stem in stems:
    source = prepare_source(stem, working_size=WORK)
    print(f"\n{stem}", flush=True)

    print("  ARM A - vary factor (level count AND ratio change together)", flush=True)
    print(f"  {'factor':>7} {'levels':>7} {'coarsest':>10} {'s/sample':>9} "
          f"{'fine':>6} {'coarse':>7} {'copy':>7} {'div':>6}", flush=True)
    for factor in FACTORS:
        pyramid, banks, sigmas = model(source, factor)
        shapes = [lv.shape for lv in pyramid]
        r = run(banks, shapes, sigmas, source)
        r |= {"stem": stem, "arm": "factor", "factor": factor, "levels": len(pyramid),
              "coarsest": f"{shapes[0][0]}x{shapes[0][1]}"}
        rows.append(r)
        print(f"  {factor:>7.2f} {len(pyramid):>7} {r['coarsest']:>10} "
              f"{r['seconds_per_sample']:>9.1f} {r['fine']:>6.2f} {r['coarse']:>7.2f} "
              f"{r['copy_fraction']:>7.4f} {r['diversity']:>6.3f}", flush=True)

    print("  ARM B - factor 0.75 fixed, keep only the finest N levels", flush=True)
    print(f"  {'levels':>7} {'coarsest':>10} {'s/sample':>9} "
          f"{'fine':>6} {'coarse':>7} {'copy':>7} {'div':>6}", flush=True)
    pyramid, banks, sigmas = model(source, 0.75)
    for n in LEVEL_COUNTS:
        if n > len(pyramid):
            continue
        sub_banks, sub_shapes = banks[-n:], [lv.shape for lv in pyramid[-n:]]
        sub_sigmas = sigmas[-n:].copy()
        # The new first level starts from pure noise and needs sigma_max, not the
        # detail budget it carried when a coarser level sat below it.
        sub_sigmas[0] = SIGMA_MAX
        r = run(sub_banks, sub_shapes, sub_sigmas, source)
        r |= {"stem": stem, "arm": "truncate", "factor": 0.75, "levels": n,
              "coarsest": f"{sub_shapes[0][0]}x{sub_shapes[0][1]}"}
        rows.append(r)
        print(f"  {n:>7} {r['coarsest']:>10} {r['seconds_per_sample']:>9.1f} "
              f"{r['fine']:>6.2f} {r['coarse']:>7.2f} {r['copy_fraction']:>7.4f} "
              f"{r['diversity']:>6.3f}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
fields = ["stem", "arm", "factor", "levels", "coarsest", "seconds_per_sample",
          "fine", "coarse", "copy_fraction", "diversity"]
csv_path = OUT / "scale_ablation.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    writer.writerows({k: r[k] for k in fields} for r in rows)

print(f"\n{'=' * 72}")
for arm, label, key in (
    ("factor", "ARM A - by factor", "factor"),
    ("truncate", "ARM B - by level count, factor fixed", "levels"),
):
    print(f"\n{label}  (mean over {len(stems)} sources)")
    print(f"  {key:>8} {'levels':>7} {'s/sample':>9} {'fine':>6} {'coarse':>7} "
          f"{'copy':>7} {'div':>6}")
    for value in sorted({r[key] for r in rows if r["arm"] == arm}):
        sel = [r for r in rows if r["arm"] == arm and r[key] == value]
        print(f"  {value:>8} {np.mean([r['levels'] for r in sel]):>7.1f} "
              f"{np.mean([r['seconds_per_sample'] for r in sel]):>9.1f} "
              f"{np.mean([r['fine'] for r in sel]):>6.2f} "
              f"{np.mean([r['coarse'] for r in sel]):>7.2f} "
              f"{np.mean([r['copy_fraction'] for r in sel]):>7.4f} "
              f"{np.mean([r['diversity'] for r in sel]):>6.3f}")

print(f"\nwrote {csv_path}")
