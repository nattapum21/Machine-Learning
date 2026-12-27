"""Minimal EEG data loader with synthetic DEAP-style fallback.

Dataset references:
- https://www.kaggle.com/datasets/samnikolas/eeg-dataset
- https://www.kaggle.com/datasets/quands/eeg-dataset
- https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATASET_URL = "https://www.kaggle.com/datasets/samnikolas/eeg-dataset"
MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR / "outputs"

EEG_CHANNELS = ["Fp1", "AF3", "F3", "F4", "AF4", "Fp2", "C3", "Cz", "C4", "T7", "T8", "O1", "Oz", "O2"]
BAND_COLS = ["delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power"]
FEATURE_COLS = EEG_CHANNELS + BAND_COLS
CLASSES = ["HVHA", "HVLA", "LVHA", "LVLA"]


def generate_synthetic_eeg(n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """Create a labeled DEAP-style synthetic EEG table when no local CSV is present."""
    rng = np.random.default_rng(seed)
    profiles = {
        "HVHA": {"F3": -1.0, "F4": 10.0, "O1": 2.0, "O2": 2.0, "alpha": 6.5, "beta": 15.0, "theta": 5.0},
        "HVLA": {"F3": 1.0, "F4": 8.0, "O1": 12.0, "O2": 12.5, "alpha": 19.0, "beta": 5.0, "theta": 7.5},
        "LVHA": {"F3": 10.5, "F4": -2.0, "O1": -3.0, "O2": -3.0, "alpha": 5.0, "beta": 16.0, "theta": 6.8},
        "LVLA": {"F3": 6.0, "F4": -9.0, "O1": -6.5, "O2": -6.5, "alpha": 9.0, "beta": 4.2, "theta": 15.0},
    }

    rows = []
    for i in range(n_samples):
        label = CLASSES[i % len(CLASSES)]
        p = profiles[label]
        row = {ch: round(float(rng.normal(p.get(ch, 0.0), 4.8)), 3) for ch in EEG_CHANNELS}
        row["delta_power"] = round(float(rng.lognormal(np.log(8.0 if label == "LVLA" else 4.0), 0.35)), 3)
        row["theta_power"] = round(float(rng.lognormal(np.log(p["theta"]), 0.35)), 3)
        row["alpha_power"] = round(float(rng.lognormal(np.log(p["alpha"]), 0.35)), 3)
        row["beta_power"] = round(float(rng.lognormal(np.log(p["beta"]), 0.35)), 3)
        row["gamma_power"] = round(float(rng.lognormal(np.log(7.0 if "HA" in label else 2.0), 0.35)), 3)
        row["emotion_label"] = label
        rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    # Inject a few missing cells to exercise imputation cleanly
    for col in ("Fp1", "F4", "alpha_power"):
        df.loc[rng.choice(df.index, size=8, replace=False), col] = np.nan
    return df


def load_eeg_data() -> tuple[pd.DataFrame, list[str], str, bool]:
    """Load local labeled EEG CSV if present; otherwise return synthetic fallback data."""
    candidates = [
        MODULE_DIR / "data_raw" / "eeg_labeled.csv",
        MODULE_DIR.parent / "features_raw.csv",
        MODULE_DIR.parent / "eeg_emotion_deap.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
            target = next((c for c in ("emotion_label", "label", "emotion") if c in df.columns), None)
            if target:
                exclude = {target, "subject_id", "trial_id", "valence", "arousal", "dominance", "liking"}
                feats = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
                if feats:
                    return df, feats, target, False

    print(f"[INFO] No local CSV found for {DATASET_URL}; using synthetic EEG fallback (400 rows).")
    return generate_synthetic_eeg(), FEATURE_COLS, "emotion_label", True
