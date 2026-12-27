"""Module 10: Complete end-to-end DEAP EEG cleaning pipeline & clustering benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import MODEL_FEATURES, NUMERIC_COLS, OUTPUT_DIR, POWER_COLS, load_dataset
from plot_result import plot_cleaning_overview, plot_final_clusters
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


def standardize_gender(val: object) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"m", "male"}:
        return "Male"
    if s in {"f", "female"}:
        return "Female"
    return str(val).strip().title()


def map_clusters(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    mapping = {}
    for c in np.unique(clusters):
        mapping[c] = y_true.mode().iloc[0] if c == -1 else y_true.iloc[clusters == c].mode().iloc[0]
    return np.array([mapping[c] for c in clusters])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    log = []

    def record(step_name: str, frame: pd.DataFrame) -> None:
        log.append(
            {
                "step": step_name,
                "rows": len(frame),
                "duplicates": int(frame.duplicated().sum()),
                "missing_cells": int(frame.isna().sum().sum()),
            }
        )

    record("1. Raw Load", df)

    df = df.copy()
    df["gender"] = df["gender"].apply(standardize_gender)
    df["electrode_quality"] = df["electrode_quality"].where(
        df["electrode_quality"].isna(),
        df["electrode_quality"].astype(str).str.strip().str.title(),
    )
    for col in ["session", "stimulus_genre", "dominant_region", "emotion_label"]:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    record("2. Fix Text/Labels", df)

    df = df.drop_duplicates().reset_index(drop=True)
    record("3. Drop Duplicates", df)

    df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = np.nan
    for col in MODEL_FEATURES + ["impedance_kohm"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    record("4. Clip EOG/EMG/Imp", df)

    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())
    for col in ["gender", "session", "stimulus_genre", "dominant_region", "electrode_quality"]:
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    df["clinical_notes"] = df["clinical_notes"].fillna("no clinical note recorded").astype(str).str.strip()
    record("5. Impute Missing", df)

    cleaning_log = pd.DataFrame(log)
    cleaning_log.to_csv(OUTPUT_DIR / "cleaning_log.csv", index=False)
    df.to_csv(OUTPUT_DIR / "cleaned_eeg_emotion_deap.csv", index=False)

    # Transform skewed PSD band powers with log1p, then StandardScaler (strictly 32ch EEG + 5 bands)
    X_model = df[MODEL_FEATURES].copy()
    for col in POWER_COLS:
        X_model[col] = np.log1p(X_model[col].clip(lower=0.0))
    X_scaled = StandardScaler().fit_transform(X_model)
    y_true = df["emotion_label"].reset_index(drop=True)

    algos = {
        "K-Means (k=4)": KMeans(n_clusters=4, random_state=42, n_init=10),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=4, linkage="ward"),
        "DBSCAN (eps=5.2)": DBSCAN(eps=5.2, min_samples=6),
    }
    algo_rows = []
    km_labels = None
    for name, model in algos.items():
        labels = model.fit_predict(X_scaled)
        if name.startswith("K-Means"):
            km_labels = labels
        n_found = len(set(labels) - {-1})
        valid = labels != -1
        if n_found >= 2 and valid.sum() > n_found:
            sil = silhouette_score(X_scaled[valid], labels[valid])
            dbi = davies_bouldin_score(X_scaled[valid], labels[valid])
            ch = calinski_harabasz_score(X_scaled[valid], labels[valid])
        else:
            sil, dbi, ch = 0.0, 0.0, 0.0
        y_pred = map_clusters(y_true, labels)
        algo_rows.append(
            {
                "algorithm": name,
                "clusters_found": n_found,
                "noise_points": int((labels == -1).sum()),
                "silhouette": round(float(sil), 4),
                "davies_bouldin": round(float(dbi), 4),
                "calinski_harabasz": round(float(ch), 2),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            }
        )
    algo_df = pd.DataFrame(algo_rows)
    algo_df.to_csv(OUTPUT_DIR / "final_clustering_benchmark.csv", index=False)

    dist_rows = []
    for metric in ["euclidean", "manhattan", "cosine"]:
        lbl = AgglomerativeClustering(n_clusters=4, metric=metric, linkage="average").fit_predict(X_scaled)
        dist_rows.append(
            {
                "distance_metric": metric.title(),
                "silhouette": round(float(silhouette_score(X_scaled, lbl, metric=metric)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, lbl)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, lbl)), 2),
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUTPUT_DIR / "distance_metric_benchmark.csv", index=False)

    pca_xy = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    plot_cleaning_overview(cleaning_log, OUTPUT_DIR)
    plot_final_clusters(pca_xy, km_labels, df, algo_df, dist_df, OUTPUT_DIR)

    print("DEAP EEG Data Cleaning Log:")
    print(cleaning_log.to_string(index=False))
    print("\nFinal Clustering Algorithm Benchmark (32ch EEG + 5 Bands):")
    print(algo_df.to_string(index=False))
    print("\nDistance Metric Benchmark:")
    print(dist_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
