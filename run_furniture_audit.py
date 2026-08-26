"""Layer 1 -- report how much patch support the furniture policy leaves.

The document asks for this to be tuned by looking at surviving patch support on a
frozen sample of images, not at raw mask area, and for the count of affected
images to be reported.

    python run_furniture_audit.py           # every policy version
    python run_furniture_audit.py v6 v7     # only versions matching these strings

The filter exists because auditing all seven versions is dominated by
`v2-extreme-components`, whose `min_component_area=1` turns every saturated pixel
into a connected component and allocates a full-frame array for each one. That
version's numbers are already recorded and do not change, so comparing a new
policy against the current one does not need to pay for it.

NOTE: this reports precision only -- how much of the image survives. It does not
measure recall, and cannot: there are no furniture labels for these 60 images.
A policy that detects nothing scores perfectly here, which is exactly how v6
shipped with zero recall on `ec2cc16d2a`. Recall is gated separately, on one
hand-labelled image, in `tests/test_furniture_real.py`.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.furniture import CURRENT_POLICY, POLICY_VERSIONS, furniture_mask, patch_acceptance
from sid.manifest import eligible_sources, load_manifest

OUT = Path(__file__).parent / "outputs" / "furniture"
FROZEN_SAMPLE_SIZE = 60
PATCH = 7

wanted = sys.argv[1:]
policies = [p for p in POLICY_VERSIONS if not wanted or any(w in p.name for w in wanted)]
if not policies:
    raise SystemExit(f"no policy matched {wanted}; have: {[p.name for p in POLICY_VERSIONS]}")

manifest = load_manifest()
eligible = eligible_sources(manifest)

# Frozen sample, fixed in advance by seed so policy tuning cannot chase it.
rng = np.random.default_rng(20260824)
sample = sorted(rng.choice(eligible, size=min(FROZEN_SAMPLE_SIZE, len(eligible)), replace=False))
print(f"frozen sample: {len(sample)} of {len(eligible)} eligible sources", flush=True)
print(f"auditing {len(policies)} policies: {', '.join(p.name for p in policies)}\n", flush=True)

rows = []
started = time.perf_counter()
for i, stem in enumerate(sample, 1):
    img = load_image(stem)
    row = {"stem": stem}
    for policy in policies:
        mask = furniture_mask(img, policy)
        row[f"{policy.name}_mask_pct"] = round(100 * float(mask.mean()), 3)
        row[f"{policy.name}_support"] = round(float(patch_acceptance(mask, PATCH, 1).mean()), 4)
    rows.append(row)
    print(
        f"  [{i:>2}/{len(sample)}] {stem} {str(img.shape):>14}  "
        f"({time.perf_counter() - started:6.1f}s elapsed)",
        flush=True,
    )

OUT.mkdir(parents=True, exist_ok=True)
# A filtered run holds different columns, so it must not overwrite the full audit.
csv_path = OUT / ("support.csv" if not wanted else f"support_{'_'.join(wanted)}.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"\n{'policy':>22} {'mask %':>8} {'support':>9} {'affected':>9} {'worst':>7}")
for policy in policies:
    masks = np.array([r[f"{policy.name}_mask_pct"] for r in rows])
    support = np.array([r[f"{policy.name}_support"] for r in rows])
    # "Affected" = the policy removed patch support beyond the fixed border cost.
    affected = int((support < 0.98 * support.max()).sum())
    print(
        f"{policy.name:>22} {masks.mean():>8.2f} {support.mean():>9.3f} "
        f"{affected:>9} {support.min():>7.3f}"
    )

current = CURRENT_POLICY if CURRENT_POLICY in policies else policies[-1]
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
print(f"\nwrote {csv_path}")
print(f"wrote {OUT / 'worst_affected.png'}")
