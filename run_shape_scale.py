"""Why elongated particles come out curved: measure object size against patch size.

The pipeline reproduces local texture well and fails on global shape -- straight
rigid rods in the source become curved worms in the samples. This script measures
the mechanism rather than asserting it.

Two conditions have to hold at the same scale for a patch bank to encode "this
object is a straight rod":

  1. the object has enough pixels to BE elongated  (aspect ratio well above 1)
  2. a patch of `size` x `size` covers the WHOLE object (coverage >= 1)

If no pyramid level satisfies both, the method cannot represent the constraint at
any scale: coarse levels see a whole object that is too small to have a shape,
fine levels see a shaped object but only a fragment of it. Chaining
locally-plausible fragments with no global constraint is a random walk, and a
random walk looks like a curve.

    python run_shape_scale.py                    # the headline source
    python run_shape_scale.py 8                  # top 8 ranked sources
    python run_shape_scale.py f32c7bd62b ec2cc16d2a

Reports per level, and the "scissors gap" -- whether any level satisfies both.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.pipeline import prepare_source
from sid.pyramid import build_pyramid
from sid.source import rank_sources

OUT = Path(__file__).parent / "outputs" / "shape_scale"
WORK = 192
PATCH = 7
FACTOR = 0.75

# An object is only "elongated" once its aspect ratio is clearly above a blob's.
# 2.2 sits between the measured coarse-level values (1.3-1.9) and the fine-level
# ones (3.8-4.1), so no source lands ambiguously on the boundary here.
ELONGATED = 2.2


def particle_shape(level: np.ndarray) -> tuple[int, float, float]:
    """Median length and width of the dark particles at one pyramid level.

    Dark-on-light is the regime of the sources this addresses. A percentile
    threshold rather than a fixed one, because levels differ in contrast.
    """
    binary = (level < np.percentile(level, 25)).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    floor = max(8, 0.0004 * level.size)  # ignore speckle, scale with the level
    lengths, widths = [], []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < floor:
            continue
        ys, xs = np.where(labels == label)
        if len(xs) < 5:
            continue
        # Minimum-area rectangle, so a tilted rod is not measured by its bounding box.
        (_, _), (w, h), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        lengths.append(max(w, h))
        widths.append(min(w, h))

    if not lengths:
        return 0, float("nan"), float("nan")
    return len(lengths), float(np.median(lengths)), float(np.median(widths))


def measure(stem: str) -> list[dict]:
    source = prepare_source(stem, working_size=WORK)
    rows = []
    for level in build_pyramid(source, factor=FACTOR, min_size=32):
        n, length, width = particle_shape(level)
        if not n:
            continue
        aspect = length / max(width, 1e-6)
        coverage = PATCH / length  # fraction of one object a patch spans
        rows.append(
            {
                "stem": stem,
                "level": f"{level.shape[0]}x{level.shape[1]}",
                "particles": n,
                "length": round(length, 2),
                "width": round(width, 2),
                "aspect": round(aspect, 2),
                "patch_covers": round(coverage, 3),
                "elongated": aspect >= ELONGATED,
                "fits_in_patch": coverage >= 1.0,
                "both": aspect >= ELONGATED and coverage >= 1.0,
            }
        )
    return rows


def main() -> None:
    args = sys.argv[1:]
    if not args:
        stems = ["f32c7bd62b"]
    elif len(args) == 1 and args[0].isdigit():
        stems = [r["stem"] for r in rank_sources()[: int(args[0])]]
    else:
        stems = args

    all_rows = []
    for stem in stems:
        rows = measure(stem)
        all_rows += rows
        print(f"\n{stem}   patch {PATCH}x{PATCH}, working size {WORK}")
        print(f"{'level':>10} {'n':>4} {'length':>7} {'width':>6} {'aspect':>7} "
              f"{'patch sees':>11}  verdict")
        for r in rows:
            if not r["elongated"]:
                verdict = "blob - too few pixels to be straight"
            elif not r["fits_in_patch"]:
                verdict = f"elongated, but patch sees only {r['patch_covers']:.0%}"
            else:
                verdict = "*** ELONGATED AND FITS ***"
            print(f"{r['level']:>10} {r['particles']:>4} {r['length']:>7.1f} {r['width']:>6.1f} "
                  f"{r['aspect']:>7.1f} {r['patch_covers']:>10.0%}  {verdict}", flush=True)

        # The gap is only meaningful for sources whose particles are elongated at all.
        # A source of round particles trivially has no level where an object is both
        # elongated and patch-sized, and that says nothing -- there is no elongation
        # for the method to lose. Counting those as gapped would inflate the result.
        if not any(r["elongated"] for r in rows):
            print("  -> round particles, not applicable (nothing elongated to preserve)")
        elif any(r["both"] for r in rows):
            print("  -> some level can represent a straight rod")
        else:
            print("  -> SCISSORS GAP: no level is both elongated and patch-sized")

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "shape_scale.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    def rows_of(stem):
        return [r for r in all_rows if r["stem"] == stem]


    elongated = [s for s in stems if any(r["elongated"] for r in rows_of(s))]
    gapped = [s for s in elongated if not any(r["both"] for r in rows_of(s))]

    print(f"\n{'=' * 66}")
    print(f"  sources with elongated particles at some level: {len(elongated)} / {len(stems)}")
    print(f"  of those, no level is both elongated and patch-sized: {len(gapped)} / {len(elongated)}")
    print(f"  (the other {len(stems) - len(elongated)} have round particles -- not applicable)")
    print(f"\nwrote {csv_path}")

if __name__ == "__main__":
    main()
