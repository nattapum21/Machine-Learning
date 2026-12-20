"""Module 06: Nonlinear data transformation (Log, Sqrt, Yeo-Johnson, Quantile)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import OTHER_NUMERIC, OUTPUT_DIR, SKEWED_COLS, load_dataset
from plot_result import plot_transformation_distributions, plot_transformation_metrics
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, StandardScaler


def map_clusters(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    mapping = {c: y_true.iloc[clusters == c].mode().iloc[0] for c in np.unique(clusters)}
    return np.array([mapping[c] for c in clusters])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset().drop_duplicates().reset_index(drop=True)
    all_cols = SKEWED_COLS + OTHER_NUMERIC

    X_imp = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(df[all_cols]),
        columns=all_cols,
    )
    # Keep values non-negative for log1p/sqrt
    for col in SKEWED_COLS:
        X_imp[col] = X_imp[col].clip(lower=0.0)

    y_true = df["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    transforms = {
        "Raw": X_imp[SKEWED_COLS].copy(),
        "Log1p": pd.DataFrame(np.log1p(X_imp[SKEWED_COLS]), columns=SKEWED_COLS),
        "Sqrt": pd.DataFrame(np.sqrt(X_imp[SKEWED_COLS]), columns=SKEWED_COLS),
        "Yeo-Johnson": pd.DataFrame(
            PowerTransformer(method="yeo-johnson").fit_transform(X_imp[SKEWED_COLS]),
            columns=SKEWED_COLS,
        ),
        "Quantile (Normal)": pd.DataFrame(
            QuantileTransformer(n_quantiles=min(200, len(X_imp)), output_distribution="normal", random_state=42).fit_transform(
                X_imp[SKEWED_COLS]
            ),
            columns=SKEWED_COLS,
        ),
    }

    # Skewness comparison table
    skew_rows = []
    for col in SKEWED_COLS:
        row = {"feature": col}
        for tname, tdf in transforms.items():
            row[tname] = round(float(tdf[col].skew()), 4)
        skew_rows.append(row)
    skew_df = pd.DataFrame(skew_rows)
    skew_df.to_csv(OUTPUT_DIR / "skewness_comparison.csv", index=False)

    # Clustering metrics after combining transformed skewed cols + other numeric cols
    metrics_rows = []
    for tname, tdf in transforms.items():
        combined = pd.concat([tdf.reset_index(drop=True), X_imp[OTHER_NUMERIC].reset_index(drop=True)], axis=1)
        X_scaled = StandardScaler().fit_transform(combined)
        km = KMeans(n_clusters=4, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        y_pred = map_clusters(y_true, labels)
        metrics_rows.append(
            {
                "transform": tname,
                "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            }
        )
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUTPUT_DIR / "transformation_clustering_metrics.csv", index=False)

    plot_transformation_distributions(transforms, ["alpha_power", "beta_power", "reaction_time_ms"], OUTPUT_DIR)
    plot_transformation_metrics(skew_df, metrics_df, OUTPUT_DIR)

    print("Skewness Comparison:")
    print(skew_df.to_string(index=False))
    print("\nTransformation Clustering Metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
