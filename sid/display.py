"""Panel rendering that matches the team lead's reference format.

Two conventions matter here, and both exist to stop a panel from flattering a
weak sample:

* **Joint normalisation.** Every panel is stretched using ONE intensity window,
  computed across all images shown together. Normalising each panel to its own
  range would stretch a washed-out sample to look full-contrast, hiding exactly
  the defect the figure is meant to reveal.
* **Occupancy.** How much of the 0-255 range a sample actually uses, relative to
  the source. The source is 255/255 by construction; a sample at 137/255 uses
  just over half the source's dynamic range.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def joint_window(images: list[np.ndarray], low: float = 1.0, high: float = 99.0):
    """One intensity window (p_low, p_high) shared by every panel."""
    stacked = np.concatenate([img.ravel() for img in images])
    return float(np.percentile(stacked, low)), float(np.percentile(stacked, high))


def occupancy(img: np.ndarray, reference: np.ndarray | None = None, low=1.0, high=99.0) -> float:
    """Dynamic range used, in 0-255 units, optionally relative to a reference.

    With `reference` given, the source scores 255/255 by definition and a sample
    scores in proportion to the range it actually occupies.
    """
    span = float(np.percentile(img, high) - np.percentile(img, low))
    if reference is None:
        return span * 255.0
    ref_span = float(np.percentile(reference, high) - np.percentile(reference, low))
    return 255.0 * span / max(ref_span, 1e-9)


def panel(
    source: np.ndarray,
    samples: list[np.ndarray],
    path: Path,
    labels: list[str] | None = None,
    title: str = "",
) -> Path:
    """Source plus samples in one row, jointly normalised, occupancy annotated."""
    images = [source, *samples]
    labels = labels or [f"A{i}" for i in range(len(samples))]
    vmin, vmax = joint_window(images)

    fig, axes = plt.subplots(1, len(images), figsize=(3.2 * len(images), 3.9))
    axes = np.atleast_1d(axes)
    for ax, img, label in zip(axes, images, ["SOURCE", *labels]):
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(
            f"{label}\noccupancy={occupancy(img, source):.1f}/255", fontsize=9, loc="left"
        )
        ax.axis("off")

    header = f"JOINT all-panel p01={vmin:.5f}, p99={vmax:.5f}"
    fig.suptitle(f"{header}\n{title}" if title else header, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
