"""Step 11 -- choose best settings.

Scores a grid of sampler settings on all four metric families plus the
multi-scale contrast profile, then applies the constraints from `choose_best`.

The constraints matter more than the objective here. Optimising the histogram
distance alone is maximised by copying the source outright, and a sampler that
emits pure speckle can match the pixel-scale statistics while having no
large-scale structure. Copying, diversity, and the scale ratios rule both out.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sid.pipeline import choose_best, prepare_source, sweep
from sid.source import rank_sources

OUT = Path(__file__).parent / "outputs" / "sweep"

stem = sys.argv[1] if len(sys.argv) > 1 else rank_sources()[0]["stem"]
source = prepare_source(stem, working_size=192)
print(f"sweeping on {stem}  {source.shape}\n", flush=True)

GRID = {
    "patch_size": [5, 7, 9],
    "headroom": [1.5, 3.0, 6.0],
    "topk": [4, 16],
}
SEEDS = [0, 1, 2]

rows = sweep(source, GRID, SEEDS, OUT)

print(f"\n{'=' * 78}")
print(f"{'patch':>5} {'head':>5} {'topk':>4} {'copy':>6} {'div':>6} "
      f"{'fine':>6} {'coarse':>7} {'hist':>7} {'grad':>7} {'sec':>6}")
for r in sorted(rows, key=lambda r: r["hist_wasserstein"] + r["grad_wasserstein"]):
    print(
        f"{r['patch_size']:>5} {r['headroom']:>5.1f} {r['topk']:>4} "
        f"{r['copy_fraction']:>6.3f} {r['mean_pairwise_rmse']:>6.3f} "
        f"{r['contrast_blur0_ratio']:>6.2f} {r['contrast_blur8_ratio']:>7.2f} "
        f"{r['hist_wasserstein']:>7.4f} {r['grad_wasserstein']:>7.4f} "
        f"{r['seconds_per_sample']:>6.1f}"
    )

print(f"\n{'=' * 78}")
try:
    best = choose_best(rows)
    print("BEST (passes copying, diversity, and scale constraints):")
    for key in ("patch_size", "factor", "headroom", "topk"):
        print(f"  {key:>12} = {best[key]}")
    print(f"  {'copy':>12} = {best['copy_fraction']:.3f}   (limit 0.05)")
    print(f"  {'diversity':>12} = {best['mean_pairwise_rmse']:.3f}   (min 0.05)")
    print(f"  {'fine ratio':>12} = {best['contrast_blur0_ratio']:.2f}   (target 1.0)")
    print(f"  {'coarse ratio':>12} = {best['contrast_blur8_ratio']:.2f}   (target 1.0)")
    (OUT / "best.json").write_text(json.dumps(best, indent=2))
except ValueError as exc:
    print(f"NO SETTING PASSED: {exc}")
    print("\nClosest by scale match:")
    scored = sorted(
        rows,
        key=lambda r: abs(r["contrast_blur0_ratio"] - 1) + abs(r["contrast_blur8_ratio"] - 1),
    )
    for r in scored[:3]:
        print(
            f"  patch {r['patch_size']} head {r['headroom']} topk {r['topk']}: "
            f"fine {r['contrast_blur0_ratio']:.2f} coarse {r['contrast_blur8_ratio']:.2f} "
            f"copy {r['copy_fraction']:.3f} div {r['mean_pairwise_rmse']:.3f}"
        )
