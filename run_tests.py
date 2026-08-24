"""Minimal zero-dependency test runner.

pip cannot reach PyPI from this machine (SSL interception), so pytest is not
available. Test files use plain functions and bare asserts, so they run under
this runner now and under pytest unchanged if it ever becomes installable.

Usage:
    python run_tests.py            # every tests/test_*.py
    python run_tests.py denoiser   # only files whose name contains "denoiser"
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).parent / "tests"


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def main(pattern: str | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).parent))
    files = sorted(TESTS_DIR.glob("test_*.py"))
    if pattern:
        files = [f for f in files if pattern in f.stem]

    passed, failures = 0, []
    for path in files:
        try:
            module = load_module(path)
        except Exception:
            failures.append((f"{path.stem} (import)", traceback.format_exc()))
            print(f"  ERROR {path.stem} — could not import")
            continue
        names = [n for n in dir(module) if n.startswith("test_")]
        for name in names:
            try:
                getattr(module, name)()
                passed += 1
                print(f"  PASS  {path.stem}::{name}")
            except Exception:
                failures.append((f"{path.stem}::{name}", traceback.format_exc()))
                print(f"  FAIL  {path.stem}::{name}")

    print(f"\n{passed} passed, {len(failures)} failed")
    for name, tb in failures:
        print(f"\n{'=' * 70}\n{name}\n{'-' * 70}\n{tb}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
