"""Data loader for Module 10: End-to-End Data Cleaning & Clustering Benchmark."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "age_gender.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

EEG_COLS = [
    "eeg_fp1",
    "eeg_f3",
    "eeg_c3",
    "eeg_p3",
    "eeg_o1",
    "eeg_f4",
    "eeg_c4",
    "eeg_p4",
]
POWER_COLS = ["alpha_power", "beta_power", "theta_power", "gamma_power"]
AFFECT_COLS = ["valence", "arousal", "dominance"]
NUMERIC_COLS = ["age"] + EEG_COLS + POWER_COLS + AFFECT_COLS + ["reaction_time_ms"]
MODEL_FEATURES = EEG_COLS + POWER_COLS + AFFECT_COLS + ["reaction_time_ms"]


def load_dataset() -> pd.DataFrame:
    """Load age_gender.csv relative to this module."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)
