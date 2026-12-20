"""Module 01: Missing data analysis and imputation strategy comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import CLUSTER_FEATURES, OUTPUT_DIR, load_dataset
from plot_result import plot_imputation_comparison, plot_missing_heatmap
from sklearn.cluster import KMeans
from sklearn.impute import KNNImputer, SimpleImputer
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


def map_clusters_to_labels(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    """Map each cluster ID to its majority ground-truth emotion label."""
    mapping = {}
    for c in np.unique(clusters):
        mask = clusters == c
        mapping[c] = y_true.iloc[mask].mode().iloc[0]
    return np.array([mapping[c] for c in clusters])


def evaluate_kmeans(X_raw: pd.DataFrame, y_true: pd.Series, strategy: str) -> dict:
    """Scale features, fit K-Means (k=4), and compute clustering + label metrics."""
    X_scaled = StandardScaler().fit_transform(X_raw)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = km.fit_predict(X_scaled)
    y_pred = map_clusters_to_labels(y_true, clusters)

    return {
        "strategy": strategy,
        "rows_used": len(X_raw),
        "silhouette": round(float(silhouette_score(X_scaled, clusters)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_scaled, clusters)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, clusters)), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    missing_summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean().values * 100).round(2),
        }
    ).sort_values("missing_count", ascending=False)
    missing_summary.to_csv(OUTPUT_DIR / "missing_summary.csv", index=False)

    X_base = df[CLUSTER_FEATURES].copy()
    y_base = df["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    results = []

    # 1. Drop rows with missing values
    keep_mask = ~X_base.isna().any(axis=1)
    results.append(
        evaluate_kmeans(X_base.loc[keep_mask], y_base.loc[keep_mask].reset_index(drop=True), "Drop Rows")
    )

    # 2. Mean Imputation
    X_mean = pd.DataFrame(SimpleImputer(strategy="mean").fit_transform(X_base), columns=CLUSTER_FEATURES)
    results.append(evaluate_kmeans(X_mean, y_base, "Mean Impute"))

    # 3. Median Imputation
    X_median = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X_base), columns=CLUSTER_FEATURES)
    results.append(evaluate_kmeans(X_median, y_base, "Median Impute"))

    # 4. Constant (0) Imputation
    X_zero = pd.DataFrame(SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(X_base), columns=CLUSTER_FEATURES)
    results.append(evaluate_kmeans(X_zero, y_base, "Zero Fill"))

    # 5. KNN Imputation (distance-aware after rough scaling)
    scaler_tmp = StandardScaler()
    X_scaled_tmp = scaler_tmp.fit_transform(X_base)
    X_knn_scaled = KNNImputer(n_neighbors=5).fit_transform(X_scaled_tmp)
    X_knn = pd.DataFrame(scaler_tmp.inverse_transform(X_knn_scaled), columns=CLUSTER_FEATURES)
    results.append(evaluate_kmeans(X_knn, y_base, "KNN Impute (k=5)"))

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(OUTPUT_DIR / "imputation_clustering_metrics.csv", index=False)

    plot_missing_heatmap(df, missing_summary, OUTPUT_DIR)
    plot_imputation_comparison(metrics_df, OUTPUT_DIR)

    print("Missing data summary (top 5):")
    print(missing_summary.head(5).to_string(index=False))
    print("\nImputation clustering metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
