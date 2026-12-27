"""Minimal EEG data loader supporting tabular & channel-by-time CSVs + synthetic fallback.

Dataset references:
- https://www.kaggle.com/datasets/samnikolas/eeg-dataset
- https://www.kaggle.com/datasets/quands/eeg-dataset
- https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR / "outputs"

EEG_CHANNELS = ["Fp1", "AF3", "F3", "F4", "AF4", "Fp2", "C3", "Cz", "C4", "T7", "T8", "O1", "Oz", "O2"]
BAND_COLS = ["delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power"]
FEATURE_COLS = EEG_CHANNELS + BAND_COLS
CLASSES = ["HVHA", "HVLA", "LVHA", "LVLA"]


def _band_powers_fft(signal: np.ndarray, fs: float = 128.0) -> dict[str, float]:
    """Compute simple mean FFT band powers from a (channels, time_samples) matrix."""
    freqs = np.fft.rfftfreq(signal.shape[1], d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(signal, axis=1)) ** 2) / max(signal.shape[1] * fs, 1.0)
    bands = {"delta_power": (0.5, 4), "theta_power": (4, 8), "alpha_power": (8, 12),
             "beta_power": (12, 30), "gamma_power": (30, 45)}
    return {k: float(psd[:, (freqs >= lo) & (freqs < hi)].mean()) for k, (lo, hi) in bands.items()}


def load_channel_time_csv(path: Path, fs: float = 128.0) -> dict[str, float]:
    """Load a channel-as-rows / time-as-columns CSV into one feature dictionary."""
    raw = pd.read_csv(path, header=None)
    if raw.iloc[:, 0].dtype == object or str(raw.iloc[:, 0].dtype).startswith("str"):
        names = [str(x).strip() for x in raw.iloc[:, 0]]
        mat = raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    else:
        mat = raw.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        names = EEG_CHANNELS[: mat.shape[0]] if mat.shape[0] <= len(EEG_CHANNELS) else [f"ch_{i}" for i in range(mat.shape[0])]
    med = np.nanmedian(mat, axis=1, keepdims=True)
    med = np.where(np.isnan(med), 0.0, med)
    mat = np.where(np.isnan(mat), med, mat)
    row = {name: float(vals.mean()) for name, vals in zip(names, mat)}
    row.update(_band_powers_fft(mat, fs=fs))
    return row


def generate_synthetic_eeg(n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate a compact synthetic labeled EEG dataset when no local CSV exists."""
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
    for col in ("Fp1", "F4", "alpha_power"):
        df.loc[rng.choice(df.index, size=8, replace=False), col] = np.nan
    return df


def load_eeg_data() -> tuple[pd.DataFrame, list[str], str, bool]:
    """Load local tabular or channel-by-time EEG CSVs if present; else synthetic fallback."""
    # 1. Standard tabular labeled CSVs
    for path in (
        MODULE_DIR / "data_raw" / "eeg_labeled.csv",
        MODULE_DIR.parent / "features_raw.csv",
        MODULE_DIR.parent / "eeg_emotion_deap.csv",
    ):
        if path.exists():
            df = pd.read_csv(path)
            df = df.drop(columns=[c for c in df.columns if str(c).lower().startswith("unnamed")])
            target = next((c for c in ("emotion_label", "label", "emotion") if c in df.columns), None)
            if target:
                exclude = {target, "subject_id", "trial_id", "valence", "arousal", "dominance", "liking"}
                feats = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
                if feats:
                    return df, feats, target, False

    # 2. Folder of channel-as-rows / time-as-columns CSVs + optional labels.csv
    raw_dir = MODULE_DIR / "data_raw"
    if raw_dir.exists():
        label_files = [p for p in sorted(raw_dir.glob("*.csv")) if "label" in p.stem.lower()]
        ch_files = [p for p in sorted(raw_dir.glob("*.csv")) if p not in label_files]
        if ch_files and label_files:
            feat_df = pd.DataFrame([load_channel_time_csv(p) for p in ch_files])
            lbl_df = pd.read_csv(label_files[0])
            target = next((c for c in ("emotion_label", "label", "emotion") if c in lbl_df.columns), lbl_df.columns[0])
            df = pd.concat([feat_df.reset_index(drop=True), lbl_df[[target]].reset_index(drop=True)], axis=1)
            return df, list(feat_df.columns), target, False

    print("[INFO] No local EEG CSV found; generating compact synthetic fallback dataset (400 rows).")
    return generate_synthetic_eeg(), FEATURE_COLS, "emotion_label", True
