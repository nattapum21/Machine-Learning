"""Data loader for Module 06: Data Transformation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "age_gender.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

SKEWED_COLS = [
    "alpha_power",
    "beta_power",
    "theta_power",
    "gamma_power",
    "reaction_time_ms",
]

OTHER_NUMERIC = [
    "eeg_fp1",
    "eeg_f3",
    "eeg_c3",
    "eeg_p3",
    "eeg_o1",
    "eeg_f4",
    "eeg_c4",
    "eeg_p4",
    "valence",
    "arousal",
    "dominance",
]


def load_dataset() -> pd.DataFrame:
    """Load age_gender.csv relative to this module."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)
