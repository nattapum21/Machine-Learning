"""Master entry point for ML-03-Classification-Decision-Tree."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODULES = [
    "01-eeg-classification",
]


def run_module(module_name: str) -> tuple[bool, float]:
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
    status = "OK" if result.returncode == 0 else "ERR"
    print(f"[{status}] {module_name} finished in {elapsed:.2f}s (exit={result.returncode})\n")
    return result.returncode == 0, elapsed


def main() -> int:
    total_start = time.perf_counter()
    results = [(name, *run_module(name)) for name in MODULES]
    passed = sum(1 for _, ok, _ in results if ok)
    total_elapsed = time.perf_counter() - total_start
    print(f"Summary: {passed}/{len(results)} modules passed in {total_elapsed:.2f}s")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
