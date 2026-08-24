"""Generate samples and render them in the team lead's panel format.

Usage:  python make_panel.py [stem] [n_samples]
Defaults to the top-ranked EMPS source and 3 samples.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sid.display import occupancy, panel
from sid.pipeline import build_model, prepare_source
from sid.sampler import SamplerConfig, sample
from sid.source import rank_sources

OUT = Path(__file__).parent / "outputs" / "report"

stem = sys.argv[1] if len(sys.argv) > 1 else rank_sources()[0]["stem"]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

source = prepare_source(stem, working_size=192)
config = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)
banks, shapes, sigmas = build_model(source, patch_size=7, max_patches=10_000)

print(f"source {stem}  {source.shape}  {len(banks)} levels, "
      f"{sum(len(b) for b in banks):,} patches")

samples = []
for seed in range(n):
    t = time.perf_counter()
    img = sample(banks, shapes, seed=seed, config=config, level_sigmas=sigmas)
    samples.append(img)
    print(f"  A{seed}: {time.perf_counter() - t:5.1f}s  "
          f"occupancy={occupancy(img, source):.1f}/255", flush=True)

path = panel(
    source,
    samples,
    OUT / f"3_panel_{stem}.png",
    title=f"{stem} | patch 7 | headroom {config.headroom} | topk {config.topk}",
)
print("wrote", path)
