"""Baseline comparison on the team's five nominated sources.

The team lead nominated five EMPS images so each student can run their own
pipeline and the results can be compared to choose a shared baseline.

**One of the five is hidden test data.** `391ef00939` is in EMPS `test.csv`
(line 77, DOI 10.1016.j.snb.2017.01.137). Choosing a baseline from results that
include it is a selection decision made with the hidden test set, which the
Phase-1 document rules out in four separate places -- the Overall schema ("select
the final method"), Layer 1 section 2 ("a model-selection decision"), rule 12
("or a selection decision") and the Layer 1 gate.

This script therefore reports it as EXCLUDED rather than silently dropping it or
silently running it. `prepare_source` would refuse it anyway.

    python run_baseline_bench.py

Everything is the shipped configuration; nothing here is tuned for the benchmark.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.evaluate import copying_stats, evaluate_set
from sid.furniture import CURRENT_POLICY, furniture_mask
from sid.manifest import load_manifest
from sid.pipeline import assert_furniture_excluded, build_model, prepare_source
from sid.pyramid import resize
from sid.sampler import SamplerConfig, sample
from sid.source import crop_status_bar
from sid.data import load_image

OUT = Path(__file__).parent / "outputs" / "baseline_bench"
WORK = 192
PATCH = 7
SEEDS = [0, 1, 2]
CONFIG = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)
TAUS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]  # copy threshold sensitivity sweep

NOMINATED = ["586dc6cc59", "802e607c7c", "2807b90ea9", "391ef00939", "434e287439"]

manifest = load_manifest()
eligible, excluded = [], []
for stem in NOMINATED:
    record = manifest.get(stem)
    if record is None:
        excluded.append((stem, "not in the EMPS manifest"))
    elif record.is_hidden:
        excluded.append((stem, f"HIDDEN TEST SPLIT (doi {record.doi})"))
    else:
        eligible.append(stem)

print("Team baseline benchmark — shipped configuration\n")
print(f"  patch {PATCH}  stride {CONFIG.stride}  topk {CONFIG.topk}  "
      f"steps/level {CONFIG.steps_per_level}  headroom {CONFIG.headroom}")
print(f"  furniture policy: {CURRENT_POLICY.name}")
print(f"  seeds: {SEEDS}   working size: {WORK}\n")

if excluded:
    print("EXCLUDED, and why:")
    for stem, why in excluded:
        print(f"  {stem}: {why}")
    print("  A baseline chosen from results including these would be a selection")
    print("  decision made with hidden test data (Phase-1 rule 12).\n")

rows, tau_rows = [], []
for stem in eligible:
    source = prepare_source(stem, working_size=WORK)

    # Mask at full resolution, then follow prepare_source's crop and resize.
    raw = crop_status_bar(load_image(stem))
    side = min(raw.shape)
    top, left = (raw.shape[0] - side) // 2, (raw.shape[1] - side) // 2
    mask = (
        resize(
            furniture_mask(raw)[top : top + side, left : left + side].astype(np.float32),
            source.shape,
        )
        > 0
    )

    banks, shapes, sigmas = build_model(source, patch_size=PATCH, max_patches=10_000, exclude=mask)
    assert_furniture_excluded(banks)

    started = time.perf_counter()
    samples = [
        sample(banks, shapes, seed=s, config=CONFIG, level_sigmas=sigmas) for s in SEEDS
    ]
    seconds = (time.perf_counter() - started) / len(SEEDS)

    m = evaluate_set(samples, source, patch_size=PATCH)

    # copy_fraction counts patches below a fixed threshold, and the nearest-
    # neighbour distances turn out to be narrowly distributed and centred
    # differently per source -- so the threshold lands at a very different point
    # of each source's CDF and the ranking is not stable. Record the whole sweep
    # and the threshold-free median, so a reader can see that rather than trust
    # one number. See STATUS.md, "The copying threshold is not a stable ranking".
    nn = copying_stats(samples[0], source, PATCH)["nn_distances"]
    tau_sweep = {f"{t:g}": round(float((nn < t).mean()), 4) for t in TAUS}
    # float() throughout: evaluate_set returns numpy scalars, and round() keeps
    # them numpy, which json.dumps cannot serialise.
    row = {
        "stem": stem,
        "seconds_per_sample": round(float(seconds), 2),
        "copy_fraction": round(float(m["copy_fraction"]), 4),
        "coverage": round(float(m["coverage"]), 4),
        "diversity_rmse": round(float(m["mean_pairwise_rmse"]), 4),
        "fine_contrast_ratio": round(float(m["contrast_blur0_ratio"]), 3),
        "coarse_contrast_ratio": round(float(m["contrast_blur8_ratio"]), 3),
        "hist_wasserstein": round(float(m["hist_wasserstein"]), 5),
        "grad_mean_ratio": round(float(m["grad_mean_ratio"]), 3),
        # Threshold-free, and therefore the number to compare across pipelines.
        "median_nn_dist": round(float(m["median_nn_dist"]), 4),
    }
    row_tau = dict(row, **{f"copy_at_tau_{k}": v for k, v in tau_sweep.items()})
    rows.append(row)
    tau_rows.append(row_tau)
    print(f"  {stem}  {seconds:5.1f}s  copy {row['copy_fraction']:.4f}  "
          f"div {row['diversity_rmse']:.3f}  fine {row['fine_contrast_ratio']:.2f}  "
          f"coarse {row['coarse_contrast_ratio']:.2f}", flush=True)

    for seed, img in zip(SEEDS, samples):
        OUT.mkdir(parents=True, exist_ok=True)
        from sid.pipeline import save_png

        save_png(img, OUT / f"{stem}_seed{seed}.png")

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "baseline_bench.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"\n{'=' * 78}")
print(f"{'stem':>12} {'s/sample':>9} {'copy':>8} {'coverage':>9} {'div':>7} "
      f"{'fine':>6} {'coarse':>7} {'grad':>6}")
for r in rows:
    print(f"{r['stem']:>12} {r['seconds_per_sample']:>9.1f} {r['copy_fraction']:>8.4f} "
          f"{r['coverage']:>9.4f} {r['diversity_rmse']:>7.3f} "
          f"{r['fine_contrast_ratio']:>6.2f} {r['coarse_contrast_ratio']:>7.2f} "
          f"{r['grad_mean_ratio']:>6.2f}")

def mean(key):
    return float(np.mean([r[key] for r in rows]))

print(f"\n{'MEAN':>12} {mean('seconds_per_sample'):>9.1f} {mean('copy_fraction'):>8.4f} "
      f"{mean('coverage'):>9.4f} {mean('diversity_rmse'):>7.3f} "
      f"{mean('fine_contrast_ratio'):>6.2f} {mean('coarse_contrast_ratio'):>7.2f} "
      f"{mean('grad_mean_ratio'):>6.2f}")

# Reported per source as well as overall: a single FAIL is far more informative
# when you can see it is one source rather than all of them.
gate = {
    "copying (<= 0.05)": bool(all(r["copy_fraction"] <= 0.05 for r in rows)),
    "diversity (>= 0.05)": bool(all(r["diversity_rmse"] >= 0.05 for r in rows)),
}
per_source_gate = {
    r["stem"]: {"copying": bool(r["copy_fraction"] <= 0.05),
                "diversity": bool(r["diversity_rmse"] >= 0.05)}
    for r in rows
}
print(f"\n{'-' * 78}")
print("copy_fraction against the threshold — the ranking is NOT stable\n")
print(f"{'stem':>12} " + " ".join(f"{'t=' + f'{t:g}':>8}" for t in TAUS) + f" {'median nn':>10}")
for r in tau_rows:
    print(f"{r['stem']:>12} " + " ".join(f"{r[f'copy_at_tau_{t:g}']:>8.3f}" for t in TAUS)
          + f" {r['median_nn_dist']:>10.4f}")

print("\nrank by copy_fraction at each threshold (1 = copies least):")
for t in TAUS:
    order = sorted(tau_rows, key=lambda r: r[f"copy_at_tau_{t:g}"])
    print(f"  t={t:<6g} " + "  <  ".join(r["stem"] for r in order))
print("\nrank by median nn distance (threshold-free, larger = copies less):")
print("  " + "  >  ".join(r["stem"] for r in sorted(tau_rows, key=lambda r: -r["median_nn_dist"])))
print("\n  Nearest-neighbour distances are narrowly spread and sit at different")
print("  places per source, so one fixed threshold cuts each source's CDF at a")
print("  different point. Compare `median_nn_dist`, or agree one threshold AND")
print("  publish the sweep. A single copy_fraction is not comparable on its own.")

print("\nShipped gates:")
for name, ok in gate.items():
    print(f"  {name:>22}: {'PASS' if ok else 'FAIL'}")
print("\n  per source:")
for stem, g in per_source_gate.items():
    verdict = "PASS" if all(g.values()) else "FAIL (" + ", ".join(k for k,v in g.items() if not v) + ")"
    print(f"    {stem:>12}: {verdict}")

summary = {
    "config": {"patch_size": PATCH, "working_size": WORK, "seeds": SEEDS,
               "furniture_policy": CURRENT_POLICY.name,
               **{k: (float(v) if isinstance(v, float) else v)
                  for k, v in vars(CONFIG).items()}},
    "environment": {"python": platform.python_version(), "machine": platform.machine(),
                    "processor": platform.processor(), "device": "CPU"},
    "excluded": [{"stem": s, "reason": r} for s, r in excluded],
    "per_source": rows,
    "copy_threshold_sweep": tau_rows,
    "copy_threshold_note": (
        "copy_fraction depends on tau and the ranking across sources is not "
        "stable; compare median_nn_dist, which needs no threshold"
    ),
    "means": {k: round(float(mean(k)), 4) for k in rows[0] if k != "stem"},
    "gates": gate,
    "gates_per_source": per_source_gate,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\nwrote {OUT / 'baseline_bench.csv'}")
print(f"wrote {OUT / 'summary.json'}")
print(f"wrote {len(rows) * len(SEEDS)} sample PNGs to {OUT}")
