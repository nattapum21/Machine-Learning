"""DEAP-based EEG dataset loader and synthetic fallback generator.

Explicitly supports the dataset structure from Kaggle:
https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data

Supported input layouts:
1. `features_raw.csv`: tabular time-series CSV with 32 EEG channel columns
   (`Fp1, AF3, F3, ..., Pz`) and rows representing time-step samples
   (e.g., 8,064 rows = 63 s @ 128 Hz). Automatically drops `Unnamed:*` columns
   and windows the time series into epoch rows with FFT spectral band powers.
2. Per-trial / per-person channel-by-time CSVs: rows = EEG channels,
   columns = time samples (`load_channel_time_file`).
3. Separate label / rating CSVs containing DEAP self-assessment scores
   (`valence`, `arousal`, `dominance`, `liking`) merged via `merge_labels_file`.
4. Full extracted Kaggle directory loader (`load_kaggle_eeg_directory`).
5. Automatic synthetic fallback (`eeg_emotion_deap.csv`) when real Kaggle
   files are not present locally so all 10 preprocessing modules run cleanly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data"

EEG_32_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "O2",
    "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6",
    "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz", "Pz",
]

LEFT_FRONTAL = ["Fp1", "AF3", "F3", "F7"]
RIGHT_FRONTAL = ["Fp2", "AF4", "F4", "F8"]
CENTRAL = ["FC5", "FC1", "C3", "Cz", "C4", "FC2", "FC6"]
TEMPORAL = ["T7", "T8"]
PARIETAL = ["CP5", "CP1", "P3", "P7", "Pz", "P4", "P8", "CP2", "CP6"]
OCCIPITAL = ["PO3", "O1", "Oz", "O2", "PO4"]

FREQ_BANDS = {
    "delta_power": (0.5, 4.0),
    "theta_power": (4.0, 8.0),
    "alpha_power": (8.0, 12.0),
    "beta_power": (12.0, 30.0),
    "gamma_power": (30.0, 45.0),
}


def extract_band_powers_from_signal(signal: np.ndarray, fs: float = 128.0) -> dict[str, float]:
    """Compute average PSD band powers from a 2D array (n_channels, n_samples) using FFT."""
    arr = np.asarray(signal, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_samples = arr.shape[1]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(arr, axis=1)) ** 2) / max(n_samples * fs, 1.0)
    out: dict[str, float] = {}
    for band_name, (low, high) in FREQ_BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        out[band_name] = float(psd[:, mask].mean()) if mask.any() else 0.0
    return out


def label_quadrant(valence: float, arousal: float, threshold: float = 5.0) -> str:
    """Map DEAP self-assessment (valence, arousal) ratings to Russell's 4 emotion quadrants."""
    if valence >= threshold and arousal >= threshold:
        return "HVHA"
    if valence >= threshold and arousal < threshold:
        return "HVLA"
    if valence < threshold and arousal >= threshold:
        return "LVHA"
    return "LVLA"


def load_features_raw_csv(
    csv_path: str | Path,
    window_size: int = 128,
    step: int = 128,
    sampling_rate_hz: float = 128.0,
) -> pd.DataFrame:
    """Load Kaggle `features_raw.csv` (time steps as rows, 32 EEG channels as columns).

    Drops trailing/leading `Unnamed:*` columns, coerces electrode readings to numeric,
    and slices the continuous stream into fixed-size epoch windows with FFT band powers.
    """
    raw = pd.read_csv(csv_path)
    drop_cols = [c for c in raw.columns if str(c).strip().lower().startswith("unnamed")]
    if drop_cols:
        raw = raw.drop(columns=drop_cols)

    present_channels = [c for c in EEG_32_CHANNELS if c in raw.columns]
    if not present_channels:
        # Fallback: treat all numeric columns as EEG channels
        present_channels = raw.select_dtypes(include=[np.number]).columns.tolist()

    sig_df = raw[present_channels].apply(pd.to_numeric, errors="coerce")
    sig_df = sig_df.interpolate(method="linear", limit_direction="both").fillna(sig_df.median())

    n_rows = len(sig_df)
    if n_rows < window_size:
        window_size = max(n_rows, 1)
        step = window_size

    epochs: list[dict[str, float]] = []
    epoch_id = 1
    for start in range(0, n_rows - window_size + 1, step):
        chunk = sig_df.iloc[start : start + window_size]
        mat = chunk.to_numpy(dtype=float, copy=True).T  # shape: (n_channels, window_size)
        row: dict[str, float] = {
            "epoch_id": epoch_id,
            "start_sample": start,
            "end_sample": start + window_size,
        }
        for ch in present_channels:
            row[ch] = float(chunk[ch].mean())
        row.update(extract_band_powers_from_signal(mat, fs=sampling_rate_hz))
        epochs.append(row)
        epoch_id += 1

    return pd.DataFrame(epochs)


def load_channel_time_file(
    channel_csv_path: str | Path,
    sampling_rate_hz: float = 128.0,
    channel_names: list[str] | None = None,
) -> dict[str, float]:
    """Load a DEAP channel-by-time CSV (rows = channels, columns = time samples) into one feature row."""
    path = Path(channel_csv_path)
    mat = pd.read_csv(path, header=None)

    if mat.iloc[:, 0].dtype == object or str(mat.iloc[:, 0].dtype).startswith("str"):
        labels = [str(x).strip() for x in mat.iloc[:, 0].tolist()]
        values = mat.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    else:
        values = mat.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
        labels = channel_names or EEG_32_CHANNELS[: values.shape[0]]

    row_medians = np.nanmedian(values, axis=1, keepdims=True)
    row_medians = np.where(np.isnan(row_medians), 0.0, row_medians)
    nan_idx = np.where(np.isnan(values))
    values[nan_idx] = np.take(row_medians[:, 0], nan_idx[0])

    features: dict[str, float] = {}
    for ch, row in zip(labels, values):
        features[ch] = float(np.mean(row))
    features.update(extract_band_powers_from_signal(values, fs=sampling_rate_hz))
    return features


def merge_labels_file(features_df: pd.DataFrame, labels_csv_path: str | Path) -> pd.DataFrame:
    """Merge a separate DEAP ratings CSV (valence, arousal, dominance[, liking]) onto EEG features."""
    labels_df = pd.read_csv(labels_csv_path)
    labels_df = labels_df.rename(columns={c: str(c).strip().lower() for c in labels_df.columns})

    key_cols = [c for c in ["subject_id", "trial_id"] if c in features_df.columns and c in labels_df.columns]
    if key_cols:
        merged = features_df.merge(labels_df, on=key_cols, how="inner")
    else:
        merged = pd.concat([features_df.reset_index(drop=True), labels_df.reset_index(drop=True)], axis=1)

    if {"valence", "arousal"}.issubset(merged.columns) and "emotion_label" not in merged.columns:
        merged["emotion_label"] = [
            label_quadrant(float(v), float(a)) for v, a in zip(merged["valence"], merged["arousal"])
        ]
    return merged


def load_kaggle_eeg_directory(
    data_dir: str | Path,
    sampling_rate_hz: float = 128.0,
    window_size: int = 128,
) -> pd.DataFrame:
    """Load an extracted Kaggle `samnikolas/eeg-dataset` folder into a unified DataFrame.

    Automatically detects:
    - `features_raw.csv` (time steps × 32 EEG channels)
    - per-trial channel-by-time CSVs (rows = channels, cols = time samples)
    - optional separate rating/label CSV (`*label*.csv`, `*rating*.csv`, `*emotion*.csv`)
    """
    folder = Path(data_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Directory not found: {folder}")

    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {folder}")

    label_candidates = [
        p for p in csv_files
        if any(k in p.stem.lower() for k in ("label", "rating", "emotion"))
    ]
    features_raw = folder / "features_raw.csv"

    if features_raw.exists():
        df = load_features_raw_csv(features_raw, window_size=window_size, step=window_size, sampling_rate_hz=sampling_rate_hz)
    else:
        channel_files = [p for p in csv_files if p not in label_candidates]
        rows = []
        for idx, ch_file in enumerate(channel_files, start=1):
            row = load_channel_time_file(ch_file, sampling_rate_hz=sampling_rate_hz)
            row["source_file"] = ch_file.name
            row.setdefault("trial_id", idx)
            rows.append(row)
        df = pd.DataFrame(rows)

    if label_candidates:
        df = merge_labels_file(df, label_candidates[0])
    return df


def inspect_dataset_schema(df: pd.DataFrame) -> dict[str, object]:
    """Summarize dataset structure and DEAP 32-channel coverage."""
    present_32 = [ch for ch in EEG_32_CHANNELS if ch in df.columns]
    missing_32 = [ch for ch in EEG_32_CHANNELS if ch not in df.columns]
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "eeg_channels_found": len(present_32),
        "eeg_channels_missing": missing_32,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "has_affect_ratings": all(c in df.columns for c in ("valence", "arousal", "dominance")),
        "has_emotion_label": "emotion_label" in df.columns,
    }


def generate_synthetic_deap_csv(output_path: str | Path, seed: int = 42) -> Path:
    """Generate a realistic DEAP-inspired 32-channel EEG CSV (40 music video trials concept)."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_path)

    n_subjects = 32
    trials_per_subj = 20  # Sampled from DEAP's 40 music-video trials (trial_id 1..40)

    profiles = {
        "HVHA": {
            "valence": (7.2, 0.75), "arousal": (7.3, 0.70), "dominance": (6.7, 0.75), "liking": (7.5, 0.75),
            "lf_shift": -1.2, "rf_shift": 12.5, "c_shift": 5.5, "t_shift": 4.0, "p_shift": 6.0, "o_shift": 2.5,
            "bands": {"delta": 3.5, "theta": 5.2, "alpha": 6.5, "beta": 14.5, "gamma": 6.8},
            "imp_mean": 9.5, "genres": ["Pop", "Rock"],
            "notes": [
                "strong right frontal shift high beta burst positive valence excited state",
                "elevated gamma power high arousal pleasant music stimulus clean contact",
                "high engagement index rapid EEG dynamics mild eye blink artifact on Fp1",
                "HVHA response lively beta rhythm strong frontal asymmetry stable impedance",
            ],
        },
        "HVLA": {
            "valence": (7.1, 0.75), "arousal": (2.8, 0.70), "dominance": (6.2, 0.75), "liking": (7.0, 0.80),
            "lf_shift": 1.0, "rf_shift": 9.0, "c_shift": -2.5, "t_shift": -3.0, "p_shift": 3.5, "o_shift": 14.0,
            "bands": {"delta": 5.0, "theta": 7.5, "alpha": 19.5, "beta": 4.8, "gamma": 2.1},
            "imp_mean": 8.0, "genres": ["Ambient", "Classical"],
            "notes": [
                "calm dominant occipital alpha wave synchronization smooth relaxed baseline",
                "HVLA pleasant classical excerpt low arousal minimal EMG muscle noise",
                "strong alpha power on O1 Oz O2 steady respiration clean electrode impedance",
                "serene mood low beta activity gentle slow wave rhythm soft eye focus",
            ],
        },
        "LVHA": {
            "valence": (2.7, 0.75), "arousal": (7.4, 0.70), "dominance": (3.3, 0.75), "liking": (2.5, 0.80),
            "lf_shift": 11.8, "rf_shift": -2.5, "c_shift": 7.5, "t_shift": 12.5, "p_shift": 1.5, "o_shift": -3.5,
            "bands": {"delta": 4.2, "theta": 6.8, "alpha": 4.9, "beta": 16.2, "gamma": 7.9},
            "imp_mean": 14.5, "genres": ["Horror", "Rock"],
            "notes": [
                "strong left frontal activation high beta stress jaw EMG noise on T7 T8",
                "LVHA tense negative stimulus elevated gamma burst rapid blink artifacts",
                "anxious response suppressed alpha power high temporal muscle interference",
                "high arousal unpleasant clip sharp frontal spikes increased electrode drift",
            ],
        },
        "LVLA": {
            "valence": (2.8, 0.75), "arousal": (2.7, 0.70), "dominance": (3.5, 0.75), "liking": (2.8, 0.80),
            "lf_shift": 6.5, "rf_shift": -10.5, "c_shift": -6.5, "t_shift": -4.0, "p_shift": -5.5, "o_shift": -7.5,
            "bands": {"delta": 11.5, "theta": 15.8, "alpha": 9.2, "beta": 4.0, "gamma": 1.6},
            "imp_mean": 11.0, "genres": ["Classical", "Ambient"],
            "notes": [
                "elevated theta and delta power subdued low energy flat affective response",
                "LVLA somber slow rhythm reduced beta and gamma across parietal channels",
                "drowsy melancholic pattern low arousal negative valence quiet recording room",
                "theta dominance weak right frontal amplitude minimal blink artifact observed",
            ],
        },
    }

    emotions = list(profiles.keys())
    qualities = ["Good", "Fair", "Noisy"]
    sessions = ["Morning", "Afternoon", "Evening"]
    regions = ["Frontal", "Central", "Temporal", "Parietal", "Occipital"]

    subj_meta = {
        f"S{s:02d}": {
            "age": int(rng.integers(19, 38)),
            "gender": rng.choice(["Male", "Female"]),
            "subject_bias": rng.normal(0.0, 2.2, size=len(EEG_32_CHANNELS)),
            "band_scale": float(rng.uniform(0.85, 1.18)),
        }
        for s in range(1, n_subjects + 1)
    }

    rows = []
    for s in range(1, n_subjects + 1):
        sid = f"S{s:02d}"
        meta = subj_meta[sid]
        trial_ids = sorted(rng.choice(np.arange(1, 41), size=trials_per_subj, replace=False))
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
            eeg_vals = ch_means + meta["subject_bias"] + rng.normal(0.0, 6.2, size=len(EEG_32_CHANNELS))
            bs = meta["band_scale"]
            row = {
                "subject_id": sid,
                "trial_id": int(t_id),
                "age": meta["age"],
                "gender": meta["gender"],
                "session": rng.choice(sessions),
                "stimulus_genre": rng.choice(p["genres"]),
                "dominant_region": rng.choice(regions),
                "electrode_quality": rng.choice(qualities, p=[0.62, 0.27, 0.11]),
                **{ch: round(float(v), 3) for ch, v in zip(EEG_32_CHANNELS, eeg_vals)},
                "delta_power": round(float(np.exp(rng.normal(np.log(p["bands"]["delta"] * bs), 0.45))), 3),
                "theta_power": round(float(np.exp(rng.normal(np.log(p["bands"]["theta"] * bs), 0.44))), 3),
                "alpha_power": round(float(np.exp(rng.normal(np.log(p["bands"]["alpha"] * bs), 0.46))), 3),
                "beta_power": round(float(np.exp(rng.normal(np.log(p["bands"]["beta"] * bs), 0.42))), 3),
                "gamma_power": round(float(np.exp(rng.normal(np.log(p["bands"]["gamma"] * bs), 0.48))), 3),
                "impedance_kohm": round(float(np.exp(rng.normal(np.log(p["imp_mean"] * 12.0), 0.35))), 1),
                "valence": round(float(np.clip(rng.normal(*p["valence"]), 1.0, 9.0)), 2),
                "arousal": round(float(np.clip(rng.normal(*p["arousal"]), 1.0, 9.0)), 2),
                "dominance": round(float(np.clip(rng.normal(*p["dominance"]), 1.0, 9.0)), 2),
                "liking": round(float(np.clip(rng.normal(*p["liking"]), 1.0, 9.0)), 2),
                "emotion_label": emo,
                "clinical_notes": rng.choice(p["notes"]),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    for idx in rng.choice(df.index, size=38, replace=False):
        g = df.at[idx, "gender"]
        df.at[idx, "gender"] = rng.choice(["male ", "M", "male"] if g == "Male" else ["female", "F", " FEMALE"])
    for idx in rng.choice(df.index, size=30, replace=False):
        df.at[idx, "electrode_quality"] = f" {df.at[idx, 'electrode_quality'].lower()} "

    bad_age = rng.choice(df.index, size=8, replace=False)
    df.loc[bad_age[:4], "age"] = rng.choice([125, 138, 144, 119], size=4)
    df.loc[bad_age[4:], "age"] = rng.choice([-2, 0, 4, 6], size=4)

    for idx in rng.choice(df.index, size=22, replace=False):
        ch = rng.choice(["Fp1", "Fp2", "AF3", "AF4"])
        df.at[idx, ch] = round(float(df.at[idx, ch] + rng.choice([-1, 1]) * rng.uniform(90, 165)), 3)
    for idx in rng.choice(df.index, size=14, replace=False):
        ch = rng.choice(["T7", "T8"])
        df.at[idx, ch] = round(float(df.at[idx, ch] + rng.choice([-1, 1]) * rng.uniform(70, 130)), 3)
    for idx in rng.choice(df.index, size=16, replace=False):
        df.at[idx, "impedance_kohm"] = round(float(rng.uniform(450, 1100)), 1)
    for idx in rng.choice(df.index, size=14, replace=False):
        b = rng.choice(list(FREQ_BANDS.keys()))
        df.at[idx, b] = round(float(df.at[idx, b] * rng.uniform(5.5, 10.5)), 3)

    for col, frac in {
        "age": 0.04, "gender": 0.03, "electrode_quality": 0.03,
        "Fp1": 0.05, "F3": 0.04, "F4": 0.04, "T7": 0.05, "O1": 0.04, "Cz": 0.03,
        "alpha_power": 0.05, "beta_power": 0.05, "theta_power": 0.04,
        "impedance_kohm": 0.05, "valence": 0.03, "arousal": 0.03, "clinical_notes": 0.04,
    }.items():
        df.loc[rng.choice(df.index, size=int(len(df) * frac), replace=False), col] = np.nan

    df = pd.concat([df, df.sample(n=24, random_state=seed)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def ensure_dataset(repo_root: str | Path) -> Path:
    """Return existing Kaggle DEAP CSV path, or auto-generate synthetic eeg_emotion_deap.csv."""
    root = Path(repo_root)
    real_path = root / "features_raw.csv"
    if real_path.exists():
        return real_path
    default_path = root / "eeg_emotion_deap.csv"
    if not default_path.exists():
        print(f"[INFO] No local Kaggle DEAP CSV found ({KAGGLE_DATASET_URL})")
        print(f"[INFO] Generating synthetic fallback dataset: {default_path.name}")
        generate_synthetic_deap_csv(default_path)
    return default_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "eeg_emotion_deap.csv"
    generate_synthetic_deap_csv(target)
    info = inspect_dataset_schema(pd.read_csv(target))
    print(f"Generated {target}")
    print("Schema check:", info)
