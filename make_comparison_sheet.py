"""One sheet: source next to its synthetic samples. Images only, no commentary.

Every row is one source and its samples at three seeds, jointly normalised so a
pale sample cannot stretch itself into looking contrasty -- the whole row shares
one intensity window, which is the only way the comparison is honest.

Labels are the source id and the seed, nothing else. Numbers belong in
`outputs/baseline_bench/baseline_bench.csv`, not on a picture.

    python make_comparison_sheet.py                  # the team's four eligible sources
    python make_comparison_sheet.py f32c7bd62b 434e287439
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.display import joint_window
from sid.furniture import furniture_mask
from sid.pipeline import assert_furniture_excluded, build_model, prepare_source
from sid.pyramid import resize
from sid.sampler import SamplerConfig, sample
from sid.source import crop_status_bar

OUT = Path(__file__).parent / "outputs" / "comparison_sheet"
WORK = 192
PATCH = 7
SEEDS = [0, 1, 2]
CONFIG = SamplerConfig(steps_per_level=8, stride=3, topk=4, headroom=3.0, window_sigma=0.15)

DEFAULT = ["586dc6cc59", "802e607c7c", "2807b90ea9", "434e287439"]
stems = sys.argv[1:] or DEFAULT


def generate(stem: str):
    source = prepare_source(stem, working_size=WORK)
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
    return source, [
        sample(banks, shapes, seed=s, config=CONFIG, level_sigmas=sigmas) for s in SEEDS
    ]


rows = []
for stem in stems:
    print(f"  {stem}", flush=True)
    rows.append((stem, *generate(stem)))

n_cols = 1 + len(SEEDS)
fig, axes = plt.subplots(
    len(rows), n_cols, figsize=(3.0 * n_cols, 3.12 * len(rows)), squeeze=False
)

for r, (stem, source, samples) in enumerate(rows):
    vmin, vmax = joint_window([source, *samples])
    for c, img in enumerate([source, *samples]):
        ax = axes[r][c]
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("0.75")
        if r == 0:
            ax.set_title("source" if c == 0 else f"seed {SEEDS[c - 1]}", fontsize=11, pad=8)
        if c == 0:
            ax.set_ylabel(stem, fontsize=9, labelpad=8)

fig.tight_layout(h_pad=0.8, w_pad=0.4)
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "comparison_sheet.png"
fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
print(f"\nwrote {path}")
