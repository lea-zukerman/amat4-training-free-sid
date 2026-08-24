"""Build the figures used to report progress to the team lead.

Every caption written here passes through `assert_no_sem_claim`: EMPS mixes SEM
and TEM without recording which is which, so these figures say "electron
microscopy". Only the RODARE arm earns the word SEM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from sid.data import load_image
from sid.manifest import assert_no_sem_claim, load_manifest, summarise
from sid.source import crop_status_bar, rank_sources

OUT = Path(__file__).parent / "outputs" / "report"


def titled(fig, text: str) -> None:
    """Set a figure title, refusing any EMPS-derived SEM claim."""
    assert_no_sem_claim(text)
    fig.suptitle(text, fontsize=12)


def figure_sources() -> Path:
    """The best eligible source candidates, with the integrity numbers on view."""
    stats = summarise()
    manifest = load_manifest()
    ranked = rank_sources()[:6]
    assert not any(manifest[r["stem"]].is_hidden for r in ranked)

    fig, axes = plt.subplots(2, 3, figsize=(13, 9.4))
    for ax, r in zip(axes.ravel(), ranked):
        ax.imshow(crop_status_bar(load_image(r["stem"])), cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"{r['stem']}  ({manifest[r['stem']].split})\n"
            f"noise {r['noise']:.4f} | structure {r['structure']:.5f}\n"
            f"contrast {r['contrast']:.2f} | uniformity {r['homogeneity']:.3f}",
            fontsize=9,
        )
        ax.axis("off")

    titled(
        fig,
        "Source selection — top 6 eligible EMPS electron-microscopy images\n"
        f"{stats['images']} images from {stats['doi_groups']} papers | "
        f"{stats['test_images']} hidden-test images across "
        f"{stats['hidden_doi_groups']} DOI groups excluded | "
        f"{stats['eligible_sources']} eligible sources\n"
        "ranked by low noise, real structure, contrast, and statistical uniformity",
    )
    fig.tight_layout()
    path = OUT / "1_source_candidates.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("wrote", figure_sources())
