"""Layer 1 -- the data spine. Grouping, hidden-test isolation, modality honesty.

Three facts about EMPS drive this module, and none of them is visible from the
file listing:

* **465 images come from 322 papers.** Images sharing a DOI are the same
  specimen photographed more than once. They are not independent, so every
  split, draw and bootstrap groups by DOI -- never by filename.
* **99 images are a hidden test set.** They may not reach a generator, a patch
  bank, a threshold, or any selection decision. `assert_not_hidden` enforces it.
* **EMPS mixes SEM and TEM and records neither.** SEM and TEM are different
  physics -- reflection versus transmission -- so an EMPS-derived claim says
  "electron microscopy" and never "SEM". `assert_no_sem_claim` enforces that.
  Inferring modality by eye and then citing that inference as evidence is
  circular; only the separately documented RODARE arm earns the word SEM.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .data import DEFAULT_ROOT

EMPS_MODALITY = "electron microscopy"


class HiddenTestLeak(AssertionError):
    """Raised when hidden-test data reaches a generator or a decision."""


class ModalityClaimError(AssertionError):
    """Raised when an EMPS-derived claim uses the word SEM."""


@dataclass(frozen=True)
class Record:
    stem: str
    doi: str
    split: str  # "train" or "test"

    @property
    def is_hidden(self) -> bool:
        return self.split == "test"


def _read_split(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def load_manifest(root: Path = DEFAULT_ROOT) -> dict[str, Record]:
    """One record per image, carrying its DOI group and split."""
    train = _read_split(root / "train.csv")
    test = _read_split(root / "test.csv")

    manifest: dict[str, Record] = {}
    with open(root / "metadata.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            stem = row["filename"].removesuffix(".png")
            split = "test" if stem in test else "train" if stem in train else "unassigned"
            manifest[stem] = Record(stem=stem, doi=row["doi"], split=split)
    return manifest


def groups(manifest: dict[str, Record]) -> dict[str, list[str]]:
    """DOI -> the image stems belonging to it."""
    out: dict[str, list[str]] = {}
    for record in manifest.values():
        out.setdefault(record.doi, []).append(record.stem)
    return out


def hidden_dois(manifest: dict[str, Record]) -> set[str]:
    """Every DOI that contributes any image to the hidden test set.

    Group-level, not image-level: a train image sharing a DOI with a test image
    is the same specimen, so using it would leak the test set just as surely.
    """
    return {r.doi for r in manifest.values() if r.is_hidden}


def eligible_sources(manifest: dict[str, Record]) -> list[str]:
    """Stems usable as generator sources: train split, and no hidden DOI."""
    blocked = hidden_dois(manifest)
    return sorted(
        r.stem for r in manifest.values() if r.split == "train" and r.doi not in blocked
    )


def assert_not_hidden(stems, manifest: dict[str, Record]) -> None:
    """Fail loudly if any stem is hidden test data, or shares a DOI with it.

    Call this before building a patch bank, choosing a parameter, or selecting a
    configuration -- anywhere hidden data could silently influence a result.
    """
    if isinstance(stems, str):
        stems = [stems]
    blocked = hidden_dois(manifest)

    leaks = []
    for stem in stems:
        record = manifest.get(stem)
        if record is None:
            leaks.append(f"{stem}: not in manifest")
        elif record.is_hidden:
            leaks.append(f"{stem}: in hidden test split")
        elif record.doi in blocked:
            leaks.append(f"{stem}: shares DOI {record.doi} with a hidden test image")

    if leaks:
        raise HiddenTestLeak(
            "hidden test data reached a generation lineage:\n  " + "\n  ".join(leaks)
        )


def assert_no_sem_claim(text: str) -> None:
    """Fail if an EMPS-derived claim uses the word SEM.

    EMPS records no per-image modality and contains both SEM and TEM, so no EMPS
    result can support an SEM claim.
    """
    words = {w.strip(".,;:!?()[]\"'").upper() for w in text.split()}
    if "SEM" in words:
        raise ModalityClaimError(
            f"EMPS-derived claim must say {EMPS_MODALITY!r}, not 'SEM':\n  {text}"
        )


def summarise(root: Path = DEFAULT_ROOT) -> dict:
    manifest = load_manifest(root)
    by_doi = groups(manifest)
    eligible = eligible_sources(manifest)
    return {
        "images": len(manifest),
        "doi_groups": len(by_doi),
        "train_images": sum(1 for r in manifest.values() if r.split == "train"),
        "test_images": sum(1 for r in manifest.values() if r.is_hidden),
        "hidden_doi_groups": len(hidden_dois(manifest)),
        "eligible_sources": len(eligible),
        "largest_group": max(len(v) for v in by_doi.values()),
        "modality": EMPS_MODALITY,
    }


if __name__ == "__main__":
    for key, value in summarise().items():
        print(f"{key:>20} {value}")
