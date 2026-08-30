"""Full AMAT-4 pipeline, end to end, in one command.

    python run_pipeline.py                 # default: 8 samples on the top source
    python run_pipeline.py <stem> <n>

Runs every layer that the local data supports and writes a report:

    L1  eligible sources, DOI grouping, hidden-test guard, furniture exclusion
    L2  pyramid + furniture-excluded multiscale patch banks
    L3  closed-form denoiser, with the N_eff concentration diagnostic
    L4  sampling, verified separately on the NIST fixture
    L5  coarse-to-fine generation + label-validity measurement
    L6  runtime profile
    L7  histogram / gradient / copying / diversity evaluation

Not covered, and reported as gaps rather than silently skipped:
    - RODARE arm (no local data) -- so no claim here says SEM
    - three-arm downstream experiment (needs a trained segmenter)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.denoiser import effective_support
from sid.display import occupancy, panel
from sid.evaluate import (
    copying_stats,
    diversity_stats,
    evaluate_set,
    gradient_distance,
    histogram_distance,
    scale_contrast,
)
from sid.furniture import CURRENT_POLICY, furniture_mask, mask_pyramid, support_fraction
from sid.manifest import EMPS_MODALITY, assert_no_sem_claim, assert_not_hidden, load_manifest, summarise
from sid.patches import build_banks, extract_patches, usable_levels
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.sampler import SamplerConfig, sample
from sid.source import crop_status_bar, rank_sources

OUT_ROOT = Path(__file__).parent / "outputs" / "pipeline"
WORK = 192
PATCH = 7

stem = sys.argv[1] if len(sys.argv) > 1 else None
n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 8
report: dict = {"modality": EMPS_MODALITY}


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


# ---------------------------------------------------------------- L1
section("L1  data spine")
manifest = load_manifest()
stats = summarise()
for key in ("images", "doi_groups", "train_images", "test_images", "hidden_doi_groups"):
    print(f"  {key:>20} {stats[key]}")

if stem is None:
    stem = rank_sources()[0]["stem"]
assert_not_hidden(stem, manifest)  # refuses hidden test data and DOI siblings
print(f"\n  source: {stem}  (split={manifest[stem].split}, doi={manifest[stem].doi})")

# Per-source output directory. A fixed path let one run silently overwrite
# another's figures and report, which is how this project came to describe a
# figure that had been replaced by a different run.
OUT = OUT_ROOT / stem
print(f"  output: {OUT}")

raw = crop_status_bar(load_image(stem))
mask_full = furniture_mask(raw, CURRENT_POLICY)
print(f"  furniture policy: {CURRENT_POLICY.name}")
print(f"  masked pixels: {100 * mask_full.mean():.2f}%")
print(f"  surviving patch support: {support_fraction(raw, PATCH):.3f}")
report["L1"] = {
    **{k: stats[k] for k in ("images", "doi_groups", "train_images", "test_images")},
    "source": stem,
    "furniture_policy": CURRENT_POLICY.name,
    "masked_fraction": round(float(mask_full.mean()), 4),
    "patch_support": round(support_fraction(raw, PATCH), 4),
}

# ---------------------------------------------------------------- L2
section("L2  pyramid and furniture-excluded patch banks")
side = min(raw.shape)
top, left = (raw.shape[0] - side) // 2, (raw.shape[1] - side) // 2
source = resize(raw[top : top + side, left : left + side], (WORK, WORK))
source_mask = resize(mask_full[top : top + side, left : left + side].astype(np.float32), (WORK, WORK)) > 0

# Coarse levels are small, so exclusion costs them proportionally far more
# patches than it costs the fine levels. Dropping the coarsest levels whose bank
# is too thin to model anything is better than sampling from 10 patches.
MIN_BANK = 200
full_pyramid = build_pyramid(source, factor=0.75, min_size=32)
full_masks = mask_pyramid(source_mask, [lv.shape for lv in full_pyramid])
full_banks = build_banks(
    full_pyramid, size=PATCH, max_patches=10_000, n_components=16, exclude_pyramid=full_masks
)
pyramid, banks = usable_levels(full_pyramid, full_banks, MIN_BANK)
if len(pyramid) < len(full_pyramid):
    dropped = len(full_pyramid) - len(pyramid)
    print(f"  dropped {dropped} coarse level(s) with fewer than {MIN_BANK} usable patches")
shapes = [lv.shape for lv in pyramid]
sigmas = detail_sigmas(pyramid, sigma_max=0.5)

print(f"  {'level':>5} {'shape':>12} {'patches':>9} {'sigma':>8}")
for i, (lv, bank, s) in enumerate(zip(pyramid, banks, sigmas)):
    print(f"  {i:>5} {str(lv.shape):>12} {len(bank):>9,} {s:>8.4f}")
print(f"  total: {sum(len(b) for b in banks):,} patches from ONE image")
report["L2"] = {
    "levels": len(pyramid),
    "patch_size": PATCH,
    "total_patches": int(sum(len(b) for b in banks)),
    "level_sigmas": [round(float(s), 4) for s in sigmas],
}

# ---------------------------------------------------------------- L3
section("L3  closed-form denoiser -- posterior concentration (N_eff)")
fine_bank = banks[-1]
queries = extract_patches(source, PATCH, 3)
print(f"  bank size {len(fine_bank):,}; N_eff = 1/sum(w^2), median over 256 queries")
print(f"  {'sigma':>8} {'N_eff':>8}  interpretation")
neff_rows = {}
for s in (0.5, 0.2, 0.1, 0.05, 0.02):
    neff = float(np.median(effective_support(queries, fine_bank, s, topk=16)))
    neff_rows[s] = neff
    note = "broad averaging (blur)" if neff > 8 else "concentrated" if neff < 3 else "moderate"
    print(f"  {s:>8.3f} {neff:>8.2f}  {note}")
report["L3"] = {"n_eff_by_sigma": {str(k): round(v, 3) for k, v in neff_rows.items()}}

# ---------------------------------------------------------------- L4/L5
section(f"L5  coarse-to-fine generation -- {n_samples} samples")
# fine_headroom is deliberately left off (None).
#
# Raising it to 25 made all four gates pass -- fine contrast went 0.61 -> 1.00
# with copying still at 0.0000 -- and made the images visibly WORSE: the rods
# shattered into fragments. The extra budget gave the finest level authority to
# erase the layout it received rather than correct it.
#
# That is a finding about the gates, not about the knob: none of them asks
# whether a particle is a whole object, so a configuration can satisfy every one
# of them while destroying shape. The honest configuration is the one that looks
# right with two gates failing, and the failing gates are reported as such.
config = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)
samples, times = [], []
print(f"  {'seed':>5} {'time':>7} {'occup':>8} {'fine':>6} {'coarse':>7}")
for seed in range(n_samples):
    t = time.perf_counter()
    img = sample(banks, shapes, seed=seed, config=config, level_sigmas=sigmas)
    times.append(time.perf_counter() - t)
    samples.append(img)
    print(
        f"  {seed:>5} {times[-1]:>6.1f}s {occupancy(img, source):>8.1f} "
        f"{img.std() / source.std():>6.2f} "
        f"{scale_contrast(img, 8.0) / scale_contrast(source, 8.0):>7.2f}",
        flush=True,
    )

# ---------------------------------------------------------------- L5 label validity
section("L5  label validity -- may the source mask be transferred?")
# Displacement: for each synthetic patch, how far is its nearest source patch
# from the same image position? If generation moves geometry, an inherited mask
# no longer describes the image and would fabricate ground truth.
probe = samples[0]
q = extract_patches(probe, PATCH, 4)
src_patches = extract_patches(source, PATCH, 4)
grid_w = len(range(0, WORK - PATCH + 1, 4))
displacements = []
for start in range(0, min(q.shape[0], 2000), 256):
    block = q[start : start + 256]
    d2 = (
        (block**2).sum(1, keepdims=True) - 2 * block @ src_patches.T + (src_patches**2).sum(1)
    )
    nn = d2.argmin(1)
    for local, match in enumerate(nn):
        qi = start + local
        dy = abs(qi // grid_w - match // grid_w) * 4
        dx = abs(qi % grid_w - match % grid_w) * 4
        displacements.append(np.hypot(dy, dx))
displacements = np.asarray(displacements)
median_disp = float(np.median(displacements))
p90_disp = float(np.percentile(displacements, 90))
print(f"  median displacement: {median_disp:.1f} px")
print(f"  90th percentile:     {p90_disp:.1f} px")
verdict = "INVALID -- masks must NOT be inherited" if median_disp > 5 else "possibly valid, verify per structure size"
print(f"  VERDICT: {verdict}")
print("  regime: EMPS is sparse (2-9 instances/image); a dense regime (~800) would")
print("          be far more sensitive to the same displacement. Never pool them.")
report["L5"] = {
    "median_displacement_px": round(median_disp, 2),
    "p90_displacement_px": round(p90_disp, 2),
    "label_transfer": "invalid" if median_disp > 5 else "conditional",
    "regime": "sparse (EMPS)",
}

# ---------------------------------------------------------------- L6
section("L6  runtime")
print(f"  per sample: {np.mean(times):.1f}s  (min {min(times):.1f}, max {max(times):.1f})")
print(f"  total for {n_samples}: {sum(times):.1f}s")
report["L6"] = {
    "seconds_per_sample": round(float(np.mean(times)), 2),
    "device": "CPU (numpy/BLAS, no GPU, no training)",
}

# ---------------------------------------------------------------- L7
section("L7  evaluation")
metrics = evaluate_set(samples, source, patch_size=PATCH)
groups = [
    ("histogram", ["hist_wasserstein", "hist_chi2"]),
    ("gradients", ["grad_wasserstein", "grad_mean_ratio"]),
    ("copying", ["copy_fraction", "median_nn_dist", "coverage"]),
    ("diversity", ["mean_pairwise_rmse", "mean_pairwise_1_minus_ssim", "pixel_std_mean"]),
    ("scale", [k for k in metrics if k.endswith("_ratio") and "contrast" in k]),
]
for name, keys in groups:
    print(f"  {name}:")
    for key in keys:
        print(f"    {key:>30} {metrics[key]:.4f}")
report["L7"] = {k: round(float(v), 4) for k, v in metrics.items()}

verdicts = []
verdicts.append(("copying", metrics["copy_fraction"] < 0.05, f"{metrics['copy_fraction']:.3f} < 0.05"))
verdicts.append(("diversity", metrics["mean_pairwise_rmse"] > 0.05, f"{metrics['mean_pairwise_rmse']:.3f} > 0.05"))
verdicts.append(("fine contrast", abs(metrics["contrast_blur0_ratio"] - 1) < 0.35, f"{metrics['contrast_blur0_ratio']:.2f} ~ 1.0"))
verdicts.append(("coarse structure", abs(metrics["contrast_blur8_ratio"] - 1) < 0.35, f"{metrics['contrast_blur8_ratio']:.2f} ~ 1.0"))
print("\n  gates:")
for name, ok, detail in verdicts:
    print(f"    [{'PASS' if ok else 'FAIL'}] {name:<18} {detail}")
report["gates"] = {name: bool(ok) for name, ok, _ in verdicts}

# ---------------------------------------------------------------- output
section("output")
OUT.mkdir(parents=True, exist_ok=True)
for seed, img in enumerate(samples):
    from sid.pipeline import save_png

    save_png(img, OUT / "synthetic_set" / f"synth_{seed:04d}.png")
claim = (
    f"Synthetic {EMPS_MODALITY} images generated from one EMPS source, "
    f"training-free, on CPU."
)
assert_no_sem_claim(claim)  # EMPS mixes SEM and TEM; only RODARE earns 'SEM'
panel(source, samples[:3], OUT / "pipeline_panel.png", title=claim)

report["gaps"] = [
    "RODARE arm not run (no local data) -- therefore no SEM claim is made anywhere",
    "three-arm downstream experiment not run (needs a trained segmenter)",
    "two-stage copying diagnostic uses single-stage nearest-neighbour only",
]
(OUT / "report.json").write_text(json.dumps(report, indent=2))
print(f"  {n_samples} images -> {OUT / 'synthetic_set'}")
print(f"  panel  -> {OUT / 'pipeline_panel.png'}")
print(f"  report -> {OUT / 'report.json'}")
print("\n  gaps (reported, not hidden):")
for gap in report["gaps"]:
    print(f"    - {gap}")
