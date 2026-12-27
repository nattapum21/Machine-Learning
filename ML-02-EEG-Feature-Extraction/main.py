"""Master script to execute all 10 DEAP EEG data preprocessing modules sequentially."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from eeg_data_loader import ensure_dataset

BASE_DIR = Path(__file__).resolve().parent

MODULES = [
    "01-missing-data",
    "02-duplicate-noise-outliers",
    "03-scaling-normalization",
    "04-encoding-categorical",
    "05-feature-engineering-selection",
    "06-data-transformation",
    "07-unstructured-data",
    "08-train-val-test-split-leakage",
    "09-reading-file-formats",
    "10-data-cleaning",
]


def run_module(module_name: str) -> tuple[bool, float]:
    """Run a sub-module's main.py in a separate Python process."""
    script_path = BASE_DIR / module_name / "main.py"
    if not script_path.exists():
        print(f"[SKIP] Missing script: {script_path}")
        return False, 0.0

    print("=" * 72)
    print(f"[RUN] {module_name} -> {script_path.name}")
    print("=" * 72)

    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE_DIR / module_name),
        check=False,
    )
    elapsed = time.perf_counter() - start

    if result.returncode == 0:
        print(f"[OK]  {module_name} completed in {elapsed:.2f}s\n")
        return True, elapsed

    print(f"[ERR] {module_name} failed with exit code {result.returncode} ({elapsed:.2f}s)\n")
    return False, elapsed


def main() -> int:
    dataset_path = ensure_dataset(BASE_DIR)
    print(f"ML-02-Data-Preprocessing (DEAP EEG Emotion): Dataset = {dataset_path.name}\n")

    total_start = time.perf_counter()
    results: list[tuple[str, bool, float]] = []

    for module in MODULES:
        ok, elapsed = run_module(module)
        results.append((module, ok, elapsed))

    total_elapsed = time.perf_counter() - total_start
    passed = sum(1 for _, ok, _ in results if ok)
    failed = len(results) - passed

    print("=" * 72)
    print("Execution Summary")
    print("=" * 72)
    for name, ok, elapsed in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:<35} {elapsed:>6.2f}s")
    print("-" * 72)
    print(f"Total: {passed}/{len(results)} passed, {failed} failed | Total time: {total_elapsed:.2f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
