"""Data loader for 01-eeg-classification: Local EEG CSV loader + synthetic fallback.

Referenced Lab 3 EEG datasets:
1. https://www.kaggle.com/datasets/samnikolas/eeg-dataset
2. https://www.kaggle.com/datasets/quands/eeg-dataset
3. https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset

Lookup order for local real/prepared data (relative to project root / module dir):
- `data_raw/` or project root `features_raw.csv` (Kaggle DEAP 32ch time-series)
- `data/cleaned_eeg_emotion_deap.csv` or `eeg_emotion_deap.csv`
- Any labeled EEG CSV matching `*.csv` placed under `01-eeg-classification/data_raw/`
If no local file is found, automatically generates a realistic synthetic labeled
32-channel DEAP-inspired EEG dataset (including missing values and mild EOG/EMG
artifacts) so the preprocessing and Decision Tree pipeline runs out-of-the-box.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
OUTPUT_DIR = MODULE_DIR / "outputs"

KAGGLE_DATASETS = [
    "https://www.kaggle.com/datasets/samnikolas/eeg-dataset",
    "https://www.kaggle.com/datasets/quands/eeg-dataset",
    "https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset",
]

EEG_32_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "O2",
    "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6",
    "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz", "Pz",
]

LEFT_FRONTAL = ["Fp1", "AF3", "F3", "F7"]
RIGHT_FRONTAL = ["Fp2", "AF4", "F4", "F8"]
FRONTAL = LEFT_FRONTAL + RIGHT_FRONTAL + ["Fz"]
CENTRAL = ["FC5", "FC1", "C3", "Cz", "C4", "FC2", "FC6"]
TEMPORAL = ["T7", "T8"]
PARIETAL = ["CP5", "CP1", "P3", "P7", "Pz", "P4", "P8", "CP2", "CP6"]
OCCIPITAL = ["PO3", "O1", "Oz", "O2", "PO4"]

LEFT_HEMISPHERE = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1",
]
RIGHT_HEMISPHERE = [
    "Fp2", "AF4", "F4", "F8", "FC6", "FC2", "C4", "T8",
    "CP6", "CP2", "P4", "P8", "PO4", "O2",
]

POWER_COLS = ["delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power"]
AFFECT_COLS = ["valence", "arousal", "dominance", "liking"]
BASELINE_FEATURES = EEG_32_CHANNELS + POWER_COLS
CLASS_ORDER = ["HVHA", "HVLA", "LVHA", "LVLA"]

FREQ_BANDS = {
    "delta_power": (0.5, 4.0),
    "theta_power": (4.0, 8.0),
    "alpha_power": (8.0, 12.0),
    "beta_power": (12.0, 30.0),
    "gamma_power": (30.0, 45.0),
}


@dataclass
class LoadedEEGData:
    df: pd.DataFrame
    source_name: str
    is_synthetic: bool
    feature_cols: list[str]
    target_col: str
    subject_col: str | None


def label_quadrant(valence: float, arousal: float, threshold: float = 5.0) -> str:
    """Map continuous DEAP valence/arousal ratings (1-9) to 4 emotion quadrants."""
    if valence >= threshold and arousal >= threshold:
        return "HVHA"
    if valence >= threshold and arousal < threshold:
        return "HVLA"
    if valence < threshold and arousal >= threshold:
        return "LVHA"
    return "LVLA"


def generate_synthetic_eeg(n_subjects: int = 32, trials_per_subject: int = 20, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic labeled 32-channel DEAP-style EEG DataFrame with missing cells & noise."""
    rng = np.random.default_rng(seed)
    profiles = {
        "HVHA": {
            "valence": (7.2, 0.75), "arousal": (7.3, 0.70), "dominance": (6.7, 0.75),
            "lf_shift": -1.2, "rf_shift": 11.5, "c_shift": 5.5, "t_shift": 4.0, "p_shift": 5.5, "o_shift": 2.0,
            "bands": {"delta": 3.5, "theta": 5.2, "alpha": 6.5, "beta": 14.5, "gamma": 6.8},
        },
        "HVLA": {
            "valence": (7.1, 0.75), "arousal": (2.8, 0.70), "dominance": (6.2, 0.75),
            "lf_shift": 1.0, "rf_shift": 8.5, "c_shift": -2.5, "t_shift": -3.0, "p_shift": 3.5, "o_shift": 13.0,
            "bands": {"delta": 5.0, "theta": 7.5, "alpha": 19.0, "beta": 4.8, "gamma": 2.1},
        },
        "LVHA": {
            "valence": (2.7, 0.75), "arousal": (7.4, 0.70), "dominance": (3.3, 0.75),
            "lf_shift": 11.0, "rf_shift": -2.5, "c_shift": 7.2, "t_shift": 11.8, "p_shift": 1.5, "o_shift": -3.5,
            "bands": {"delta": 4.2, "theta": 6.8, "alpha": 4.9, "beta": 16.0, "gamma": 7.8},
        },
        "LVLA": {
            "valence": (2.8, 0.75), "arousal": (2.7, 0.70), "dominance": (3.5, 0.75),
            "lf_shift": 6.2, "rf_shift": -9.8, "c_shift": -6.2, "t_shift": -4.0, "p_shift": -5.2, "o_shift": -7.0,
            "bands": {"delta": 11.2, "theta": 15.2, "alpha": 9.0, "beta": 4.0, "gamma": 1.6},
        },
    }

    emotions = CLASS_ORDER
    rows: list[dict[str, object]] = []
    for s in range(1, n_subjects + 1):
        sid = f"S{s:02d}"
        subj_bias = rng.normal(0.0, 2.3, size=len(EEG_32_CHANNELS))
        band_scale = float(rng.uniform(0.84, 1.20))
        trial_ids = sorted(rng.choice(np.arange(1, 41), size=trials_per_subject, replace=False))
        for t_id in trial_ids:
            emo = emotions[(s * 3 + int(t_id)) % len(emotions)]
            p = profiles[emo]
            ch_means = np.array([
                p["lf_shift"] if ch in LEFT_FRONTAL else
                p["rf_shift"] if ch in RIGHT_FRONTAL else
                p["c_shift"] if ch in CENTRAL else
                p["t_shift"] if ch in TEMPORAL else
                p["p_shift"] if ch in PARIETAL else
                p["o_shift"] if ch in OCCIPITAL else
                0.5 * (p["lf_shift"] + p["rf_shift"])
                for ch in EEG_32_CHANNELS
            ])
            eeg_vals = ch_means + subj_bias + rng.normal(0.0, 6.8, size=len(EEG_32_CHANNELS))
            row: dict[str, object] = {
                "subject_id": sid,
                "trial_id": int(t_id),
                **{ch: round(float(v), 3) for ch, v in zip(EEG_32_CHANNELS, eeg_vals)},
                "delta_power": round(float(np.exp(rng.normal(np.log(p["bands"]["delta"] * band_scale), 0.45))), 3),
                "theta_power": round(float(np.exp(rng.normal(np.log(p["bands"]["theta"] * band_scale), 0.44))), 3),
                "alpha_power": round(float(np.exp(rng.normal(np.log(p["bands"]["alpha"] * band_scale), 0.46))), 3),
                "beta_power": round(float(np.exp(rng.normal(np.log(p["bands"]["beta"] * band_scale), 0.42))), 3),
                "gamma_power": round(float(np.exp(rng.normal(np.log(p["bands"]["gamma"] * band_scale), 0.48))), 3),
                "valence": round(float(np.clip(rng.normal(*p["valence"]), 1.0, 9.0)), 2),
                "arousal": round(float(np.clip(rng.normal(*p["arousal"]), 1.0, 9.0)), 2),
                "dominance": round(float(np.clip(rng.normal(*p["dominance"]), 1.0, 9.0)), 2),
                "emotion_label": emo,
            }
            rows.append(row)

    df = pd.DataFrame(rows)

    # Inject mild realistic EEG sensor issues so preprocessing steps are meaningfully exercised
    for idx in rng.choice(df.index, size=18, replace=False):
        ch = rng.choice(["Fp1", "Fp2", "AF3", "AF4"])
        df.at[idx, ch] = round(float(df.at[idx, ch] + rng.choice([-1, 1]) * rng.uniform(85, 150)), 3)
    for idx in rng.choice(df.index, size=12, replace=False):
        ch = rng.choice(["T7", "T8"])
        df.at[idx, ch] = round(float(df.at[idx, ch] + rng.choice([-1, 1]) * rng.uniform(65, 120)), 3)
    for col, frac in {
        "Fp1": 0.04, "F3": 0.04, "F4": 0.03, "T7": 0.04, "O1": 0.03, "Cz": 0.03,
        "alpha_power": 0.04, "beta_power": 0.04, "theta_power": 0.03,
    }.items():
        df.loc[rng.choice(df.index, size=int(len(df) * frac), replace=False), col] = np.nan

    # Add a handful of duplicate rows to demonstrate deduplication
    df = pd.concat([df, df.sample(n=16, random_state=seed)], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def extract_eeg_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract classic neuroscience EEG features from 32 channels + 5 frequency bands."""
    out = pd.DataFrame(index=df.index)
    eps = 1e-6
    if not set(EEG_32_CHANNELS).issubset(df.columns):
        return out

    # Frontal Alpha Asymmetry (Davidson model) & hemispheric difference
    out["faa_f4_f3"] = df["F4"] - df["F3"]
    out["faa_af4_af3"] = df["AF4"] - df["AF3"]
    out["hemispheric_asym"] = df[RIGHT_HEMISPHERE].mean(axis=1) - df[LEFT_HEMISPHERE].mean(axis=1)

    # Regional mean amplitudes across 10-20 montage
    out["frontal_mean"] = df[FRONTAL].mean(axis=1)
    out["central_mean"] = df[CENTRAL].mean(axis=1)
    out["temporal_mean"] = df[TEMPORAL].mean(axis=1)
    out["parietal_mean"] = df[PARIETAL].mean(axis=1)
    out["occipital_mean"] = df[OCCIPITAL].mean(axis=1)

    # Differential Entropy (DE) spatial proxy per brain lobe
    const = 2.0 * np.pi * np.e
    for name, cols in [
        ("de_frontal", FRONTAL),
        ("de_central", CENTRAL),
        ("de_parietal", PARIETAL),
        ("de_occipital", OCCIPITAL),
    ]:
        var = df[cols].var(axis=1).clip(lower=eps)
        out[name] = 0.5 * np.log(const * var)

    # Spectral band ratios & engagement index
    if set(POWER_COLS).issubset(df.columns):
        out["alpha_beta_ratio"] = np.log1p(df["alpha_power"].clip(lower=0) / (df["beta_power"].clip(lower=0) + eps))
        out["theta_beta_ratio"] = np.log1p(df["theta_power"].clip(lower=0) / (df["beta_power"].clip(lower=0) + eps))
        out["gamma_alpha_ratio"] = np.log1p(df["gamma_power"].clip(lower=0) / (df["alpha_power"].clip(lower=0) + eps))
        out["engagement_index"] = np.log1p(
            df["beta_power"].clip(lower=0)
            / (df["alpha_power"].clip(lower=0) + df["theta_power"].clip(lower=0) + eps)
        )
        out["total_band_power"] = np.log1p(df[POWER_COLS].clip(lower=0).sum(axis=1))

    out["eeg_spatial_rms"] = np.sqrt((df[EEG_32_CHANNELS] ** 2).mean(axis=1))
    return out


def _try_load_local_csv(candidates: list[Path]) -> tuple[pd.DataFrame, Path] | None:
    for path in candidates:
        if path.exists() and path.is_file():
            df = pd.read_csv(path)
            unnamed = [c for c in df.columns if str(c).strip().lower().startswith("unnamed")]
            if unnamed:
                df = df.drop(columns=unnamed)
            return df, path
    return None


def _detect_target_column(df: pd.DataFrame) -> str | None:
    for cand in ["emotion_label", "label", "emotion", "stress_label", "target", "class", "status"]:
        for col in df.columns:
            if col.strip().lower() == cand:
                return col
    return None


def load_eeg_dataset() -> LoadedEEGData:
    """Load local labeled EEG CSV if available; otherwise generate synthetic fallback data."""
    candidates = [
        MODULE_DIR / "data_raw" / "eeg_labeled.csv",
        PROJECT_ROOT / "data_raw" / "eeg_labeled.csv",
        MODULE_DIR / "data" / "cleaned_eeg_emotion_deap.csv",
        PROJECT_ROOT / "data" / "cleaned_eeg_emotion_deap.csv",
        PROJECT_ROOT / "eeg_emotion_deap.csv",
        MODULE_DIR / "eeg_emotion_deap.csv",
        PROJECT_ROOT / "features_raw.csv",
    ]
    raw_dir = MODULE_DIR / "data_raw"
    if raw_dir.exists():
        candidates.extend(sorted(raw_dir.glob("*.csv")))

    loaded = _try_load_local_csv(candidates)
    if loaded is not None:
        df, path = loaded
        target_col = _detect_target_column(df)
        if target_col is None and {"valence", "arousal"}.issubset({c.lower() for c in df.columns}):
            col_map = {c.lower(): c for c in df.columns}
            df["emotion_label"] = [
                label_quadrant(float(v), float(a))
                for v, a in zip(df[col_map["valence"]], df[col_map["arousal"]])
            ]
            target_col = "emotion_label"

        if target_col is not None:
            excluded = set(AFFECT_COLS) | {
                target_col, "subject_id", "trial_id", "gender", "session",
                "stimulus_genre", "dominant_region", "electrode_quality",
                "clinical_notes", "age", "impedance_kohm",
            }
            numeric_feats = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c not in excluded and c.lower() not in excluded
            ]
            subject_col = "subject_id" if "subject_id" in df.columns else None
            if numeric_feats:
                return LoadedEEGData(
                    df=df,
                    source_name=str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name,
                    is_synthetic=False,
                    feature_cols=numeric_feats,
                    target_col=target_col,
                    subject_col=subject_col,
                )

    # Clear synthetic fallback so `python main.py` always succeeds cleanly
    print("[INFO] No local labeled EEG CSV found for Lab 3 datasets:")
    for url in KAGGLE_DATASETS:
        print(f"       - {url}")
    print("[INFO] Generating synthetic DEAP-style 32-channel EEG fallback dataset (656 rows w/ duplicates & missing cells).")
    df_syn = generate_synthetic_eeg(n_subjects=32, trials_per_subject=20, seed=42)
    return LoadedEEGData(
        df=df_syn,
        source_name="synthetic_deap_32ch_eeg (fallback)",
        is_synthetic=True,
        feature_cols=list(BASELINE_FEATURES),
        target_col="emotion_label",
        subject_col="subject_id",
    )
