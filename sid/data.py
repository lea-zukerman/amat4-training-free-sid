"""Load the EMPS dataset and verify the local copy is complete."""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ROOT = Path(r"C:\Users\USER\amat4-project\emps")

# Expected contents, from the dataset specification.
EXPECTED = {"images": 465, "segmaps": 465, "train": 366, "test": 99, "instances": 11535}


def list_stems(root: Path = DEFAULT_ROOT) -> list[str]:
    """Return every image stem (filename without extension), sorted."""
    return sorted(p.stem for p in (root / "images").glob("*.png"))


def _read_split(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_image(stem: str, root: Path = DEFAULT_ROOT) -> np.ndarray:
    """Load one EMPS image as float32 grayscale in [0, 1]."""
    with Image.open(root / "images" / f"{stem}.png") as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    return arr / 255.0


def load_segmap(stem: str, root: Path = DEFAULT_ROOT) -> np.ndarray:
    """Load one EMPS instance map as int32 labels (0 = background)."""
    with Image.open(root / "segmaps" / f"{stem}.png") as im:
        return np.asarray(im, dtype=np.int32)


def verify_dataset(root: Path = DEFAULT_ROOT) -> dict:
    """Check the local EMPS copy against the published counts."""
    images = list_stems(root)
    segmaps = sorted(p.stem for p in (root / "segmaps").glob("*.png"))
    train = _read_split(root / "train.csv")
    test = _read_split(root / "test.csv")

    dtypes: dict[str, int] = {}
    n_instances = 0
    for stem in segmaps:
        seg = load_segmap(stem, root)
        dtypes[seg.dtype.name] = dtypes.get(seg.dtype.name, 0) + 1
        n_instances += len(np.unique(seg)) - 1  # drop background label 0

    with open(root / "metadata.csv", newline="", encoding="utf-8") as fh:
        n_regions = sum(len(ast.literal_eval(row["regions"])) for row in csv.DictReader(fh))

    report = {
        "n_images": len(images),
        "n_segmaps": len(segmaps),
        "n_paired": len(set(images) & set(segmaps)),
        "n_train": len(train),
        "n_test": len(test),
        "split_covers_all": set(train) | set(test) == set(images),
        "segmap_dtypes": dtypes,
        "n_instances": n_instances,
        "n_regions": n_regions,
    }
    report["ok"] = (
        report["n_images"] == EXPECTED["images"]
        and report["n_segmaps"] == EXPECTED["segmaps"]
        and report["n_train"] == EXPECTED["train"]
        and report["n_test"] == EXPECTED["test"]
        and report["n_instances"] == EXPECTED["instances"]
        and report["split_covers_all"]
    )
    return report


if __name__ == "__main__":
    for key, value in verify_dataset().items():
        print(f"{key:20s} {value}")
