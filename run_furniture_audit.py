"""Layer 1 -- report how much patch support the furniture policy leaves.

The document asks for this to be tuned by looking at surviving patch support on a
frozen sample of images, not at raw mask area, and for the count of affected
images to be reported.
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
from sid.data import load_image
from sid.furniture import POLICY_VERSIONS, furniture_mask, patch_acceptance
from sid.manifest import eligible_sources, load_manifest

OUT = Path(__file__).parent / "outputs" / "furniture"
FROZEN_SAMPLE_SIZE = 60
PATCH = 7

manifest = load_manifest()
eligible = eligible_sources(manifest)

# Frozen sample, fixed in advance by seed so policy tuning cannot chase it.
rng = np.random.default_rng(20260824)
sample = sorted(rng.choice(eligible, size=min(FROZEN_SAMPLE_SIZE, len(eligible)), replace=False))
print(f"frozen sample: {len(sample)} of {len(eligible)} eligible sources\n")

rows = []
for stem in sample:
    img = load_image(stem)
    row = {"stem": stem}
    for policy in POLICY_VERSIONS:
        mask = furniture_mask(img, policy)
        row[f"{policy.name}_mask_pct"] = round(100 * float(mask.mean()), 3)
        row[f"{policy.name}_support"] = round(float(patch_acceptance(mask, PATCH, 1).mean()), 4)
    rows.append(row)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "support.csv", "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"{'policy':>22} {'mask %':>8} {'support':>9} {'affected':>9} {'worst':>7}")
for policy in POLICY_VERSIONS:
    masks = np.array([r[f"{policy.name}_mask_pct"] for r in rows])
    support = np.array([r[f"{policy.name}_support"] for r in rows])
    # "Affected" = the policy removed patch support beyond the fixed border cost.
    affected = int((support < 0.98 * support.max()).sum())
    print(
        f"{policy.name:>22} {masks.mean():>8.2f} {support.mean():>9.3f} "
        f"{affected:>9} {support.min():>7.3f}"
    )

current = POLICY_VERSIONS[-1]
support = np.array([r[f"{current.name}_support"] for r in rows])
worst_idx = np.argsort(support)[:6]

fig, axes = plt.subplots(2, 6, figsize=(19, 6.6))
for col, idx in enumerate(worst_idx):
    stem = rows[idx]["stem"]
    img = load_image(stem)
    mask = furniture_mask(img, current)
    axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0, col].set_title(f"{stem}\nsupport {support[idx]:.2f}", fontsize=8)
    overlay = np.stack([img] * 3, axis=-1)
    overlay[mask] = [1.0, 0.2, 0.2]
    axes[1, col].imshow(overlay)
    axes[1, col].set_title("excluded (red)", fontsize=8)
    for ax in (axes[0, col], axes[1, col]):
        ax.axis("off")

fig.suptitle(
    f"Figure-furniture exclusion — {current.name} — the 6 worst-affected images "
    f"of a frozen {len(sample)}-image sample",
    fontsize=12,
)
fig.tight_layout()
fig.savefig(OUT / "worst_affected.png", dpi=105, bbox_inches="tight")
print(f"\nwrote {OUT / 'support.csv'}")
print(f"wrote {OUT / 'worst_affected.png'}")
