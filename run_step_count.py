"""How many diffusion steps per level are actually needed?

The task document asks this directly in Layer 4 ("How many sampling steps are
actually needed? What happens with too few steps?") and Layer 6 asks every
acceleration to be classified as changing only runtime or changing the generated
distribution -- by testing, not by reasoning.

The shipped configuration uses 8, and `run_optimize.py` only ever compared 8
against 16. The direction where an interesting answer could live -- fewer than 8 --
was never swept. This sweeps it, over several sources so the answer is not read
off one image.

    python run_step_count.py            # 6 top-ranked sources
    python run_step_count.py 12
    python run_step_count.py f32c7bd62b ec2cc16d2a

Two questions are separated deliberately, because they have different answers:

  * does the measured distribution change?   (the four evaluation metrics)
  * does the individual image change?        (RMSE against the 8-step image at
                                              the same seed)

An acceleration can leave every statistic intact while producing a different
picture, and the honest report says so rather than picking whichever framing
sounds better.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.evaluate import copying_stats, diversity_stats, scale_contrast
from sid.pipeline import build_model, prepare_source
from sid.sampler import SamplerConfig, sample
from sid.source import rank_sources

OUT = Path(__file__).parent / "outputs" / "step_count"
WORK = 192
PATCH = 7
STEPS = [1, 2, 4, 8, 16]
BASELINE = 8  # the shipped value, so every other count is compared against it
SEEDS = [0, 1]

args = sys.argv[1:]
if not args:
    stems = [r["stem"] for r in rank_sources()[:6]]
elif len(args) == 1 and args[0].isdigit():
    stems = [r["stem"] for r in rank_sources()[: int(args[0])]]
else:
    stems = args

print(f"{len(stems)} sources x {len(STEPS)} step counts x {len(SEEDS)} seeds\n", flush=True)

rows = []
for stem in stems:
    source = prepare_source(stem, working_size=WORK)
    banks, shapes, sigmas = build_model(source, patch_size=PATCH, max_patches=10_000)

    by_steps = {}
    print(f"{stem}", flush=True)
    print(f"{'  steps':>8} {'s/sample':>9} {'fine':>6} {'coarse':>7} {'copy':>7} "
          f"{'div':>6} {'vs 8-step':>10}", flush=True)

    for T in STEPS:
        config = SamplerConfig(
            steps_per_level=T, stride=3, topk=4, headroom=3.0, window_sigma=0.15
        )
        started = time.perf_counter()
        samples = [
            sample(banks, shapes, seed=s, config=config, level_sigmas=sigmas) for s in SEEDS
        ]
        seconds = (time.perf_counter() - started) / len(SEEDS)
        by_steps[T] = samples

        fine = float(np.mean([s.std() for s in samples])) / float(source.std())
        coarse = float(np.mean([scale_contrast(s, 8.0) for s in samples])) / scale_contrast(
            source, 8.0
        )
        copy = float(
            np.mean([copying_stats(s, source, PATCH)["copy_fraction"] for s in samples])
        )
        div = float(diversity_stats(samples)["mean_pairwise_rmse"])

        # Same seed, different step count: how different is the actual picture?
        if BASELINE in by_steps:
            drift = float(
                np.mean(
                    [
                        np.sqrt(((a - b) ** 2).mean())
                        for a, b in zip(samples, by_steps[BASELINE])
                    ]
                )
            )
        else:
            drift = float("nan")

        rows.append(
            {
                "stem": stem,
                "steps": T,
                "seconds_per_sample": round(seconds, 2),
                "fine": round(fine, 4),
                "coarse": round(coarse, 4),
                "copy_fraction": round(copy, 4),
                "diversity": round(div, 4),
                "rmse_vs_baseline": round(drift, 4) if drift == drift else "",
            }
        )
        print(f"{T:>8} {seconds:>9.1f} {fine:>6.2f} {coarse:>7.2f} {copy:>7.4f} "
              f"{div:>6.3f} {drift:>10.4f}", flush=True)
    print(flush=True)

OUT.mkdir(parents=True, exist_ok=True)
csv_path = OUT / "step_count.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("=" * 72)
print("Across all sources, per step count (mean over sources):\n")
print(f"{'steps':>6} {'s/sample':>9} {'fine':>6} {'coarse':>7} {'copy':>7} {'div':>6} "
      f"{'rmse vs 8':>10}")
for T in STEPS:
    sel = [r for r in rows if r["steps"] == T]
    drift = [r["rmse_vs_baseline"] for r in sel if r["rmse_vs_baseline"] != ""]
    print(
        f"{T:>6} {np.mean([r['seconds_per_sample'] for r in sel]):>9.1f} "
        f"{np.mean([r['fine'] for r in sel]):>6.2f} "
        f"{np.mean([r['coarse'] for r in sel]):>7.2f} "
        f"{np.mean([r['copy_fraction'] for r in sel]):>7.4f} "
        f"{np.mean([r['diversity'] for r in sel]):>6.3f} "
        f"{(np.mean(drift) if drift else float('nan')):>10.4f}"
    )

fine_1 = np.mean([r["fine"] for r in rows if r["steps"] == 1])
fine_8 = np.mean([r["fine"] for r in rows if r["steps"] == BASELINE])
sec_1 = np.mean([r["seconds_per_sample"] for r in rows if r["steps"] == 1])
sec_8 = np.mean([r["seconds_per_sample"] for r in rows if r["steps"] == BASELINE])
print(f"\n  1 step vs {BASELINE}: fine contrast {fine_1:.3f} vs {fine_8:.3f} "
      f"({abs(fine_1 - fine_8):.3f} apart), {sec_8 / sec_1:.1f}x faster")
print(f"\nwrote {csv_path}")
