"""Layer 4 gate -- verify the sampler on the NIST fixture before trusting EMPS.

The document is explicit: verify here first. NIST set 1 is a clean reference with
a known mask and controlled geometry, so "did this produce structure or mush?"
has an answer. On EMPS there is no ground truth, and a broken sampler can look
merely stylistically off for a long time.

Two checks the fixture makes possible and EMPS does not:

* **Bimodality.** The reference is two-valued by construction. If the samples'
  intensity histogram collapses to one mode, the sampler is averaging structure
  away -- visible as a number, not a judgement call.
* **Region separation.** Thresholding a sample at the reference's midpoint must
  yield regions whose intensities are as far apart as the reference's are.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.display import occupancy, panel
from sid.evaluate import gradient_distance, histogram_distance, scale_contrast
from sid.nist import load_clean, load_mask
from sid.patches import build_banks
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.sampler import SamplerConfig, sample

OUT = Path(__file__).parent / "outputs" / "nist"
WORK = 192
N_SEEDS = 3

clean = load_clean(1)
mask = load_mask(1)
source = resize(clean, (WORK, WORK))

# The reference is two-valued; recover those two levels to score samples against.
lo, hi = float(clean[~mask].mean()), float(clean[mask].mean())
midpoint = 0.5 * (lo + hi)
print(f"NIST set 1: two levels at {lo:.3f} and {hi:.3f}, midpoint {midpoint:.3f}")
print(f"source {source.shape}, std {source.std():.4f}\n")

pyramid = build_pyramid(source, factor=0.75, min_size=32)
banks = build_banks(pyramid, size=7, max_patches=10_000, n_components=16)
shapes = [lv.shape for lv in pyramid]
sigmas = detail_sigmas(pyramid, sigma_max=0.5)

config = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

samples = []
print(f"{'seed':>5} {'time':>7} {'occup':>7} {'separation':>11} {'hist_w':>8} {'grad_r':>7}")
for seed in range(N_SEEDS):
    t = time.perf_counter()
    img = sample(banks, shapes, seed=seed, config=config, level_sigmas=sigmas)
    samples.append(img)

    dark, bright = img[img < midpoint], img[img >= midpoint]
    separation = (bright.mean() - dark.mean()) if dark.size and bright.size else 0.0
    print(
        f"{seed:>5} {time.perf_counter() - t:>6.1f}s {occupancy(img, source):>7.1f} "
        f"{separation:>11.3f} {histogram_distance(source, img)['wasserstein']:>8.4f} "
        f"{gradient_distance(source, img)['mean_ratio']:>7.2f}",
        flush=True,
    )

ref_separation = hi - lo
mean_sep = float(np.mean([
    (s[s >= midpoint].mean() - s[s < midpoint].mean()) for s in samples
]))
print(f"\nreference separation {ref_separation:.3f}  |  samples {mean_sep:.3f}  "
      f"|  ratio {mean_sep / ref_separation:.2f}")
print(f"coarse structure ratio: "
      f"{np.mean([scale_contrast(s, 8.0) for s in samples]) / scale_contrast(source, 8.0):.2f}")

path = panel(source, samples, OUT / "nist_set1_panel.png",
             title="Layer 4 gate — NIST set 1 fixture (pixels only, no calibration)")
print("wrote", path)
