"""Module 05: DEAP EEG feature extraction (FAA, asymmetry, DE proxy, band ratios), MI & PCA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import (
    BAND_POWER_COLS,
    CENTRAL,
    EEG_32_CHANNELS,
    FRONTAL,
    LEFT_HEMISPHERE,
    OCCIPITAL,
    OUTPUT_DIR,
    PARIETAL,
    RAW_FEATURES,
    RIGHT_HEMISPHERE,
    TEMPORAL,
    load_dataset,
)
from plot_result import plot_correlation_heatmap, plot_selection_and_pca
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler


def map_clusters(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    mapping = {c: y_true.iloc[clusters == c].mode().iloc[0] for c in np.unique(clusters)}
    return np.array([mapping[c] for c in clusters])


def extract_eeg_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract classic DEAP EEG emotion features from 32 channels + band powers."""
    out = df.copy()
    eps = 1e-6

    # Frontal Alpha Asymmetry (Davidson model markers)
    out["faa_f4_f3"] = out["F4"] - out["F3"]
    out["faa_af4_af3"] = out["AF4"] - out["AF3"]
    out["hemispheric_asym"] = out[RIGHT_HEMISPHERE].mean(axis=1) - out[LEFT_HEMISPHERE].mean(axis=1)

    # Regional mean potentials
    out["frontal_mean"] = out[FRONTAL].mean(axis=1)
    out["central_mean"] = out[CENTRAL].mean(axis=1)
    out["temporal_mean"] = out[TEMPORAL].mean(axis=1)
    out["parietal_mean"] = out[PARIETAL].mean(axis=1)
    out["occipital_mean"] = out[OCCIPITAL].mean(axis=1)

    # Differential Entropy (DE) spatial proxy per brain lobe: 0.5 * ln(2*pi*e*var)
    const = 2.0 * np.pi * np.e
    for name, cols in [
        ("de_frontal", FRONTAL),
        ("de_central", CENTRAL),
        ("de_parietal", PARIETAL),
        ("de_occipital", OCCIPITAL),
    ]:
        var = out[cols].var(axis=1).clip(lower=eps)
        out[name] = 0.5 * np.log(const * var)

    # Spectral band ratios & cognitive engagement index
    out["alpha_beta_ratio"] = np.log1p(out["alpha_power"] / (out["beta_power"] + eps))
    out["theta_beta_ratio"] = np.log1p(out["theta_power"] / (out["beta_power"] + eps))
    out["gamma_alpha_ratio"] = np.log1p(out["gamma_power"] / (out["alpha_power"] + eps))
    out["engagement_index"] = np.log1p(out["beta_power"] / (out["alpha_power"] + out["theta_power"] + eps))
    out["total_band_power"] = np.log1p(out[BAND_POWER_COLS].sum(axis=1))

    # Global 32-channel RMS amplitude
    out["eeg_spatial_rms"] = np.sqrt((out[EEG_32_CHANNELS] ** 2).mean(axis=1))
    return out


def eval_set(X: np.ndarray, y_str: pd.Series, name: str) -> dict:
    labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X)
    y_pred = map_clusters(y_str, labels)
    return {
        "feature_set": name,
        "n_features": X.shape[1],
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
        "accuracy": round(float(accuracy_score(y_str, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_str, y_pred, average="macro", zero_division=0)), 4),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset().drop_duplicates().reset_index(drop=True)

    X_raw = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df[RAW_FEATURES]), columns=RAW_FEATURES)
    for col in RAW_FEATURES:
        q1, q3 = X_raw[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        X_raw[col] = X_raw[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    y_str = df["emotion_label"].astype(str).str.strip().reset_index(drop=True)
    y_int = LabelEncoder().fit_transform(y_str)

    X_full = extract_eeg_features(X_raw)
    eng_only_cols = [c for c in X_full.columns if c not in RAW_FEATURES]

    vt = VarianceThreshold(threshold=0.01).fit(X_full)
    kept_cols = [c for c, ok in zip(X_full.columns, vt.get_support()) if ok]

    mi_scores = mutual_info_classif(X_full[kept_cols], y_int, random_state=42)
    imp_df = (
        pd.DataFrame(
            {
                "feature": kept_cols,
                "variance": X_full[kept_cols].var().round(4).values,
                "mutual_info": np.round(mi_scores, 4),
                "is_engineered": [c in eng_only_cols for c in kept_cols],
            }
        )
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    top10_cols = imp_df["feature"].head(10).tolist()
    top12_cols = imp_df["feature"].head(12).tolist()

    X_raw_s = StandardScaler().fit_transform(X_raw)
    X_eng_only_s = StandardScaler().fit_transform(X_full[eng_only_cols])
    X_full_s = StandardScaler().fit_transform(X_full)
    X_top10_s = StandardScaler().fit_transform(X_full[top10_cols])

    pca_full = PCA(random_state=42).fit(X_full_s)
    n_pca = 12
    pca_df = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, n_pca + 1)],
            "explained_variance_ratio": np.round(pca_full.explained_variance_ratio_[:n_pca], 4),
            "cumulative_variance": np.round(np.cumsum(pca_full.explained_variance_ratio_[:n_pca]), 4),
        }
    )
    pca_df.to_csv(OUTPUT_DIR / "pca_variance.csv", index=False)

    X_pca_6 = PCA(n_components=6, random_state=42).fit_transform(X_full_s)

    metrics_df = pd.DataFrame(
        [
            eval_set(X_raw_s, y_str, "Raw 32ch+Bands (37)"),
            eval_set(X_eng_only_s, y_str, f"Extracted EEG ({len(eng_only_cols)})"),
            eval_set(X_full_s, y_str, f"Combined ({X_full.shape[1]})"),
            eval_set(X_top10_s, y_str, "Top-10 MI Selected"),
            eval_set(X_pca_6, y_str, "PCA (6 Components)"),
        ]
    )
    metrics_df.to_csv(OUTPUT_DIR / "selection_clustering_metrics.csv", index=False)

    plot_correlation_heatmap(X_full, top12_cols, OUTPUT_DIR)
    plot_selection_and_pca(imp_df, pca_df, metrics_df, OUTPUT_DIR)

    print("Top 12 DEAP EEG Features by Mutual Information:")
    print(imp_df.head(12).to_string(index=False))
    print("\nFeature Extraction / Selection / PCA Clustering Metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
