"""Does adding noise to a clean source stop it copying?

The 40-source study found that source **noise** is the strongest predictor of
generating rather than copying (Spearman -0.56, p=0.0002), and `structure` second
(-0.47). Those are correlations over sources that differ in many ways at once.

This tests it causally: take one source, add synthetic noise to it, change
nothing else, and measure. If copying falls monotonically with added noise then
noise is doing the work, and a source that copies is not necessarily a source
that must be discarded -- it may be a source that can be repaired.

**The confound this has to rule out.** The bank is built from the noisy source, so
the samples inherit that noise, so their distance to the *clean* source grows for
free. Copying is therefore measured twice: against the clean source, and against
the noisy source the bank was actually built from. Only a fall in the second is
evidence of less copying; the first alone would be an artefact of the metric.

    python run_noise_injection.py                    # the team's four sources
    python run_noise_injection.py 586dc6cc59 2807b90ea9

Writes a metrics CSV and a panel so the images can be judged, not just the
numbers -- `fine_headroom=25` passed every gate in this project while visibly
destroying the particles.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.display import joint_window
from sid.evaluate import copying_stats, diversity_stats, scale_contrast
from sid.pipeline import build_model, prepare_source
from sid.sampler import SamplerConfig, sample
from sid.source import estimate_noise

OUT = Path(__file__).parent / "outputs" / "noise_injection"
WORK = 192
PATCH = 7
SEEDS = [0, 1]
AMPLITUDES = [0.0, 0.02, 0.04, 0.08]
NOISE_SEED = 7  # fixed, so the injected noise is identical across sources
CONFIG = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

DEFAULT = ["586dc6cc59", "802e607c7c", "2807b90ea9", "434e287439"]
stems = sys.argv[1:] or DEFAULT

rows, panels = [], []
for stem in stems:
    clean = prepare_source(stem, working_size=WORK)
    print(f"\n{stem}   source noise {estimate_noise(clean):.4f}", flush=True)
    print(f"{'added':>7} {'copy vs clean':>14} {'copy vs bank':>13} {'median_nn':>10} "
          f"{'fine':>6} {'coarse':>7} {'div':>7} {'out noise':>10}", flush=True)

    per_amp = []
    for amp in AMPLITUDES:
        rng = np.random.default_rng(NOISE_SEED)
        source = (
            np.clip(clean + amp * rng.normal(size=clean.shape), 0, 1).astype(np.float32)
            if amp
            else clean
        )
        banks, shapes, sigmas = build_model(source, patch_size=PATCH, max_patches=10_000)
        samples = [
            sample(banks, shapes, seed=s, config=CONFIG, level_sigmas=sigmas) for s in SEEDS
        ]

        # Against the clean source, and against the noisy source the bank came from.
        c_clean = [copying_stats(s, clean, PATCH) for s in samples]
        c_bank = [copying_stats(s, source, PATCH) for s in samples]

        row = {
            "stem": stem,
            "added_noise": amp,
            "copy_vs_clean": round(float(np.mean([c["copy_fraction"] for c in c_clean])), 4),
            "copy_vs_bank_source": round(float(np.mean([c["copy_fraction"] for c in c_bank])), 4),
            "median_nn_vs_bank": round(float(np.mean([c["median_nn_dist"] for c in c_bank])), 4),
            "fine": round(float(np.mean([s.std() for s in samples])) / float(clean.std()), 3),
            "coarse": round(
                float(np.mean([scale_contrast(s, 8.0) for s in samples]))
                / scale_contrast(clean, 8.0),
                3,
            ),
            "diversity": round(float(diversity_stats(samples)["mean_pairwise_rmse"]), 4),
            "output_noise": round(float(np.mean([estimate_noise(s) for s in samples])), 4),
        }
        rows.append(row)
        per_amp.append((amp, samples[0]))
        print(f"{amp:>7.2f} {row['copy_vs_clean']:>14.4f} {row['copy_vs_bank_source']:>13.4f} "
              f"{row['median_nn_vs_bank']:>10.4f} {row['fine']:>6.2f} {row['coarse']:>7.2f} "
              f"{row['diversity']:>7.3f} {row['output_noise']:>10.4f}", flush=True)

    panels.append((stem, clean, per_amp))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "noise_injection.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

n_cols = 1 + len(AMPLITUDES)
fig, axes = plt.subplots(len(panels), n_cols, figsize=(2.9 * n_cols, 3.05 * len(panels)),
                         squeeze=False)
for r, (stem, clean, per_amp) in enumerate(panels):
    vmin, vmax = joint_window([clean] + [img for _, img in per_amp])
    axes[r][0].imshow(clean, cmap="gray", vmin=vmin, vmax=vmax)
    axes[r][0].set_ylabel(stem, fontsize=9, labelpad=6)
    if r == 0:
        axes[r][0].set_title("source", fontsize=10, pad=8)
    for c, (amp, img) in enumerate(per_amp, start=1):
        axes[r][c].imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        if r == 0:
            axes[r][c].set_title("no added noise" if amp == 0 else f"+{amp:g} noise",
                                 fontsize=10, pad=8)
    for c in range(n_cols):
        axes[r][c].set_xticks([]); axes[r][c].set_yticks([])
        for side in axes[r][c].spines.values():
            side.set_color("0.75")

fig.tight_layout(h_pad=0.8, w_pad=0.4)
path = OUT / "noise_injection.png"
fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")

print(f"\n{'=' * 78}")
print(f"{'stem':>12} " + " ".join(f"{'+' + f'{a:g}':>9}" for a in AMPLITUDES)
      + "   (copy vs the bank source)")
for stem in stems:
    sel = [r for r in rows if r["stem"] == stem]
    print(f"{stem:>12} " + " ".join(f"{r['copy_vs_bank_source']:>9.4f}" for r in sel))

print(f"\n{'stem':>12} " + " ".join(f"{'+' + f'{a:g}':>9}" for a in AMPLITUDES) + "   (fine contrast)")
for stem in stems:
    sel = [r for r in rows if r["stem"] == stem]
    print(f"{stem:>12} " + " ".join(f"{r['fine']:>9.2f}" for r in sel))

print(f"\nwrote {OUT / 'noise_injection.csv'}")
print(f"wrote {path}")
