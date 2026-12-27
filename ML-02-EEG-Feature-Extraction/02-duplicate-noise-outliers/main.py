"""Module 02: Duplicate epochs, EOG/EMG artifact detection, IQR clipping & distance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import OUTPUT_DIR, SIGNAL_FEATURES, load_dataset
from plot_result import plot_clustering_before_after, plot_outlier_boxplots
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


def map_clusters(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    mapping = {c: y_true.iloc[clusters == c].mode().iloc[0] for c in np.unique(clusters)}
    return np.array([mapping[c] for c in clusters])


def iqr_clip(df: pd.DataFrame, cols: list[str], factor: float = 1.5) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    total_flagged = 0
    for col in cols:
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - factor * iqr, q3 + factor * iqr
        total_flagged += int(((out[col] < low) | (out[col] > high)).sum())
        out[col] = out[col].clip(low, high)
    return out, total_flagged


def eval_stage(X: pd.DataFrame, y: pd.Series, stage: str) -> tuple[dict, np.ndarray, np.ndarray]:
    X_scaled = StandardScaler().fit_transform(X)
    labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_scaled)
    y_pred = map_clusters(y, labels)
    pca_xy = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    metrics = {
        "stage": stage,
        "rows": len(X),
        "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "macro_f1": round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4),
    }
    return metrics, pca_xy, labels


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_dataset()

    exact_dups = int(raw.duplicated().sum())
    bad_age = int(((raw["age"] < 10) | (raw["age"] > 100)).sum())

    imputer = SimpleImputer(strategy="median")
    X_raw_imp = pd.DataFrame(imputer.fit_transform(raw[SIGNAL_FEATURES]), columns=SIGNAL_FEATURES)
    y_raw = raw["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    # Artifact diagnostics
    z_scores = (X_raw_imp - X_raw_imp.mean()) / X_raw_imp.std(ddof=0)
    z_rows = int((z_scores.abs() > 3.0).any(axis=1).sum())
    _, iqr_cells = iqr_clip(X_raw_imp, SIGNAL_FEATURES)
    iqr_row_mask = pd.Series(False, index=X_raw_imp.index)
    for col in SIGNAL_FEATURES:
        q1, q3 = X_raw_imp[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_row_mask |= (X_raw_imp[col] < q1 - 1.5 * iqr) | (X_raw_imp[col] > q3 + 1.5 * iqr)
    iqr_rows = int(iqr_row_mask.sum())

    iso_preds = IsolationForest(contamination=0.05, random_state=42).fit_predict(StandardScaler().fit_transform(X_raw_imp))
    iso_rows = int((iso_preds == -1).sum())

    # EOG / EMG specific spikes (|uV| > 60)
    eog_spikes = int((raw[["Fp1", "Fp2", "AF3", "AF4"]].abs() > 60).any(axis=1).sum())
    emg_spikes = int((raw[["T7", "T8"]].abs() > 60).any(axis=1).sum())

    summary_df = pd.DataFrame(
        [
            {"check": "exact_duplicate_epochs", "count": exact_dups},
            {"check": "impossible_age_rows (<10 or >100)", "count": bad_age},
            {"check": "eog_frontal_blink_epochs (|uV|>60)", "count": eog_spikes},
            {"check": "emg_temporal_muscle_epochs (|uV|>60)", "count": emg_spikes},
            {"check": "zscore_outlier_rows (|z|>3)", "count": z_rows},
            {"check": "iqr_outlier_rows (1.5*IQR)", "count": iqr_rows},
            {"check": "iqr_outlier_cells_clipped", "count": iqr_cells},
            {"check": "isolation_forest_outliers (5%)", "count": iso_rows},
        ]
    )
    summary_df.to_csv(OUTPUT_DIR / "duplicate_outlier_summary.csv", index=False)

    dedup = raw.drop_duplicates().reset_index(drop=True)
    X_dedup = pd.DataFrame(imputer.fit_transform(dedup[SIGNAL_FEATURES]), columns=SIGNAL_FEATURES)
    y_dedup = dedup["emotion_label"].astype(str).str.strip().reset_index(drop=True)
    X_iqr_clip, _ = iqr_clip(X_dedup, SIGNAL_FEATURES)

    keep_iso = IsolationForest(contamination=0.05, random_state=42).fit_predict(StandardScaler().fit_transform(X_dedup)) == 1
    X_iso_drop = X_dedup.loc[keep_iso].reset_index(drop=True)
    y_iso_drop = y_dedup.loc[keep_iso].reset_index(drop=True)

    m_raw, pca_raw, lbl_raw = eval_stage(X_raw_imp, y_raw, "Raw (dups + EOG/EMG spikes)")
    m_dedup, _, _ = eval_stage(X_dedup, y_dedup, "Deduplicated")
    m_clip, pca_clip, lbl_clip = eval_stage(X_iqr_clip, y_dedup, "Dedup + IQR Clipped")
    m_iso, _, _ = eval_stage(X_iso_drop, y_iso_drop, "Dedup + IsolationForest Drop")

    metrics_df = pd.DataFrame([m_raw, m_dedup, m_clip, m_iso])
    metrics_df.to_csv(OUTPUT_DIR / "denoising_clustering_metrics.csv", index=False)

    X_clean_scaled = StandardScaler().fit_transform(X_iqr_clip)
    dist_rows = []
    for metric_name in ["euclidean", "manhattan", "cosine"]:
        lbl = AgglomerativeClustering(n_clusters=4, metric=metric_name, linkage="average").fit_predict(X_clean_scaled)
        dist_rows.append(
            {
                "distance_metric": metric_name.title(),
                "silhouette": round(float(silhouette_score(X_clean_scaled, lbl, metric=metric_name)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_clean_scaled, lbl)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_clean_scaled, lbl)), 2),
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUTPUT_DIR / "distance_metrics_comparison.csv", index=False)

    focus = ["Fp1", "AF3", "T7", "alpha_power", "impedance_kohm"]
    plot_outlier_boxplots(X_raw_imp, X_iqr_clip, focus, OUTPUT_DIR)
    plot_clustering_before_after(pca_raw, lbl_raw, pca_clip, lbl_clip, dist_df, OUTPUT_DIR)

    print("DEAP EEG Duplicate & Artifact Summary:")
    print(summary_df.to_string(index=False))
    print("\nDenoising Clustering Metrics:")
    print(metrics_df.to_string(index=False))
    print("\nDistance Metrics Comparison:")
    print(dist_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
