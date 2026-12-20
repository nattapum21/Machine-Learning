"""Module 03: Feature scaling and normalization impact on K-Means clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import OUTPUT_DIR, SCALE_FEATURES, load_dataset
from plot_result import plot_metrics_and_elbow, plot_scaling_distributions
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, Normalizer, RobustScaler, StandardScaler


def map_clusters(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    mapping = {c: y_true.iloc[clusters == c].mode().iloc[0] for c in np.unique(clusters)}
    return np.array([mapping[c] for c in clusters])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset().drop_duplicates().reset_index(drop=True)

    X_imp = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(df[SCALE_FEATURES]),
        columns=SCALE_FEATURES,
    )
    # Clip extreme spikes so scaling comparison reflects typical ranges
    for col in SCALE_FEATURES:
        q1, q3 = X_imp[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        X_imp[col] = X_imp[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    y_true = df["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    scalers = {
        "Unscaled": None,
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
        "L2 Normalizer": Normalizer(norm="l2"),
    }

    scaled_dfs: dict[str, pd.DataFrame] = {}
    metrics_rows = []
    for name, scaler in scalers.items():
        arr = X_imp.values if scaler is None else scaler.fit_transform(X_imp)
        scaled_dfs[name] = pd.DataFrame(arr, columns=SCALE_FEATURES)

        km = KMeans(n_clusters=4, random_state=42, n_init=10)
        labels = km.fit_predict(arr)
        y_pred = map_clusters(y_true, labels)
        metrics_rows.append(
            {
                "scaler": name,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(arr, labels)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(arr, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(arr, labels)), 2),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUTPUT_DIR / "scaling_comparison_metrics.csv", index=False)

    # k-selection curve (Elbow + Silhouette) for k=2..8
    X_std = scaled_dfs["StandardScaler"].values
    X_raw = scaled_dfs["Unscaled"].values
    k_rows = []
    for k in range(2, 9):
        km_s = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_std)
        km_r = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_raw)
        k_rows.append(
            {
                "k": k,
                "inertia_standard": round(float(km_s.inertia_), 2),
                "silhouette_standard": round(float(silhouette_score(X_std, km_s.labels_)), 4),
                "inertia_unscaled": round(float(km_r.inertia_), 2),
                "silhouette_unscaled": round(float(silhouette_score(X_raw, km_r.labels_)), 4),
            }
        )
    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(OUTPUT_DIR / "k_selection_scores.csv", index=False)

    plot_scaling_distributions(scaled_dfs, ["eeg_fp1", "alpha_power", "reaction_time_ms"], OUTPUT_DIR)
    plot_metrics_and_elbow(metrics_df, k_df, OUTPUT_DIR)

    print("Scaling Comparison Metrics (K-Means k=4):")
    print(metrics_df.to_string(index=False))
    print("\nK-Selection Scores:")
    print(k_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
