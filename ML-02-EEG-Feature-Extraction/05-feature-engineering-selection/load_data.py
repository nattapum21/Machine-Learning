"""Data loader for Module 05: DEAP EEG Feature Extraction & Selection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "features_raw.csv" if (REPO_ROOT / "features_raw.csv").exists() else REPO_ROOT / "eeg_emotion_deap.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

EEG_32_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "O2",
    "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6",
    "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz", "Pz",
]
BAND_POWER_COLS = ["delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power"]
RAW_FEATURES = EEG_32_CHANNELS + BAND_POWER_COLS

# Regional groups (international 10-20 system)
LEFT_HEMISPHERE = ["Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "P3", "P7", "PO3", "O1"]
RIGHT_HEMISPHERE = ["Fp2", "AF4", "F4", "F8", "FC6", "FC2", "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2"]
FRONTAL = ["Fp1", "Fp2", "AF3", "AF4", "F3", "F4", "F7", "F8", "Fz"]
CENTRAL = ["FC5", "FC1", "C3", "Cz", "C4", "FC2", "FC6"]
TEMPORAL = ["T7", "T8"]
PARIETAL = ["CP5", "CP1", "P3", "P7", "Pz", "P4", "P8", "CP2", "CP6"]
OCCIPITAL = ["PO3", "O1", "Oz", "O2", "PO4"]


def load_dataset() -> pd.DataFrame:
    """Load DEAP-based EEG emotion dataset relative to this module."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)
