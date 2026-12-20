"""Module 02: Duplicate removal, noise cleaning, outlier handling, and distance metrics."""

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
        flagged = ((out[col] < low) | (out[col] > high)).sum()
        total_flagged += int(flagged)
        out[col] = out[col].clip(low, high)
    return out, total_flagged


def eval_stage(X: pd.DataFrame, y: pd.Series, stage: str) -> tuple[dict, np.ndarray, np.ndarray]:
    X_scaled = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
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

    # Impute missing numeric cells first so outlier detectors can inspect all rows
    imputer = SimpleImputer(strategy="median")
    X_raw_imp = pd.DataFrame(imputer.fit_transform(raw[SIGNAL_FEATURES]), columns=SIGNAL_FEATURES)
    y_raw = raw["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    # Z-score outliers
    z_scores = (X_raw_imp - X_raw_imp.mean()) / X_raw_imp.std(ddof=0)
    z_outlier_rows = int((z_scores.abs() > 3.0).any(axis=1).sum())

    # IQR outlier count
    X_clipped_all, iqr_cell_flags = iqr_clip(X_raw_imp, SIGNAL_FEATURES)
    iqr_row_mask = pd.Series(False, index=X_raw_imp.index)
    for col in SIGNAL_FEATURES:
        q1, q3 = X_raw_imp[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_row_mask |= (X_raw_imp[col] < q1 - 1.5 * iqr) | (X_raw_imp[col] > q3 + 1.5 * iqr)
    iqr_outlier_rows = int(iqr_row_mask.sum())

    # Isolation Forest
    iso = IsolationForest(contamination=0.05, random_state=42)
    iso_preds = iso.fit_predict(StandardScaler().fit_transform(X_raw_imp))
    iso_outlier_rows = int((iso_preds == -1).sum())

    summary_df = pd.DataFrame(
        [
            {"check": "exact_duplicate_rows", "count": exact_dups},
            {"check": "impossible_age_rows (<10 or >100)", "count": bad_age},
            {"check": "zscore_outlier_rows (|z|>3)", "count": z_outlier_rows},
            {"check": "iqr_outlier_rows (1.5*IQR)", "count": iqr_outlier_rows},
            {"check": "iqr_outlier_cells_clipped", "count": iqr_cell_flags},
            {"check": "isolation_forest_outliers (5%)", "count": iso_outlier_rows},
        ]
    )
    summary_df.to_csv(OUTPUT_DIR / "duplicate_outlier_summary.csv", index=False)

    # Deduplicate + clean impossible ages
    dedup = raw.drop_duplicates().reset_index(drop=True)
    dedup.loc[(dedup["age"] < 10) | (dedup["age"] > 100), "age"] = np.nan
    X_dedup = pd.DataFrame(imputer.fit_transform(dedup[SIGNAL_FEATURES]), columns=SIGNAL_FEATURES)
    y_dedup = dedup["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    # Clip outliers (IQR)
    X_iqr_clip, _ = iqr_clip(X_dedup, SIGNAL_FEATURES)

    # Remove IsolationForest outliers
    iso_dedup = IsolationForest(contamination=0.05, random_state=42)
    keep_iso = iso_dedup.fit_predict(StandardScaler().fit_transform(X_dedup)) == 1
    X_iso_drop = X_dedup.loc[keep_iso].reset_index(drop=True)
    y_iso_drop = y_dedup.loc[keep_iso].reset_index(drop=True)

    m_raw, pca_raw, lbl_raw = eval_stage(X_raw_imp, y_raw, "Raw (with dups & outliers)")
    m_dedup, _, _ = eval_stage(X_dedup, y_dedup, "Deduplicated")
    m_clip, pca_clip, lbl_clip = eval_stage(X_iqr_clip, y_dedup, "Dedup + IQR Clipped")
    m_iso, _, _ = eval_stage(X_iso_drop, y_iso_drop, "Dedup + IsolationForest Drop")

    metrics_df = pd.DataFrame([m_raw, m_dedup, m_clip, m_iso])
    metrics_df.to_csv(OUTPUT_DIR / "denoising_clustering_metrics.csv", index=False)

    # Distance metrics comparison (Euclidean vs Manhattan vs Cosine) on cleaned data
    X_clean_scaled = StandardScaler().fit_transform(X_iqr_clip)
    dist_results = []
    for metric_name in ["euclidean", "manhattan", "cosine"]:
        agg = AgglomerativeClustering(n_clusters=4, metric=metric_name, linkage="average")
        c_lbl = agg.fit_predict(X_clean_scaled)
        dist_results.append(
            {
                "distance_metric": metric_name.title(),
                "silhouette": round(float(silhouette_score(X_clean_scaled, c_lbl, metric=metric_name)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_clean_scaled, c_lbl)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_clean_scaled, c_lbl)), 2),
            }
        )
    dist_df = pd.DataFrame(dist_results)
    dist_df.to_csv(OUTPUT_DIR / "distance_metrics_comparison.csv", index=False)

    plot_cols = ["age", "eeg_fp1", "alpha_power", "beta_power", "reaction_time_ms"]
    raw_plot_df = pd.concat([raw[["age"]].fillna(raw["age"].median()), X_raw_imp[plot_cols[1:]]], axis=1)
    clean_age = dedup["age"].fillna(dedup["age"].median())
    clean_plot_df = pd.concat([clean_age, X_iqr_clip[plot_cols[1:]]], axis=1)
    plot_outlier_boxplots(raw_plot_df, clean_plot_df, plot_cols, OUTPUT_DIR)
    plot_clustering_before_after(pca_raw, lbl_raw, pca_clip, lbl_clip, dist_df, OUTPUT_DIR)

    print("Duplicate & Outlier Summary:")
    print(summary_df.to_string(index=False))
    print("\nDenoising Clustering Metrics:")
    print(metrics_df.to_string(index=False))
    print("\nDistance Metrics Comparison:")
    print(dist_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
