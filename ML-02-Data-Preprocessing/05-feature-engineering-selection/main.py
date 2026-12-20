"""Module 05: EEG feature engineering, selection (MI/Variance), and PCA reduction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import OUTPUT_DIR, RAW_FEATURES, load_dataset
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


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-inspired EEG asymmetry, band ratios, and affect features."""
    out = df.copy()
    eps = 1e-6
    eeg_cols = ["eeg_fp1", "eeg_f3", "eeg_c3", "eeg_p3", "eeg_o1", "eeg_f4", "eeg_c4", "eeg_p4"]
    band_cols = ["alpha_power", "beta_power", "theta_power", "gamma_power"]

    out["frontal_asymmetry"] = out["eeg_f4"] - out["eeg_f3"]
    out["parietal_asymmetry"] = out["eeg_p4"] - out["eeg_p3"]
    out["alpha_beta_ratio"] = np.log1p(out["alpha_power"] / (out["beta_power"] + eps))
    out["theta_beta_ratio"] = np.log1p(out["theta_power"] / (out["beta_power"] + eps))
    out["eeg_mean_amp"] = out[eeg_cols].mean(axis=1)
    out["eeg_std_amp"] = out[eeg_cols].std(axis=1)
    out["total_band_power"] = np.log1p(out[band_cols].sum(axis=1))
    out["valence_arousal_product"] = out["valence"] * out["arousal"]
    return out


def eval_set(X: np.ndarray, y_str: pd.Series, name: str) -> dict:
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = km.fit_predict(X)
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
    df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = np.nan

    X_raw = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(df[RAW_FEATURES]),
        columns=RAW_FEATURES,
    )
    for col in RAW_FEATURES:
        q1, q3 = X_raw[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        X_raw[col] = X_raw[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    y_str = df["emotion_label"].astype(str).str.strip().reset_index(drop=True)
    y_int = LabelEncoder().fit_transform(y_str)

    X_eng = engineer_features(X_raw)
    all_eng_cols = list(X_eng.columns)

    # Variance threshold check (all pass > 0.01 before scaling)
    vt = VarianceThreshold(threshold=0.01)
    vt.fit(X_eng)
    kept_vt_cols = [c for c, ok in zip(all_eng_cols, vt.get_support()) if ok]

    # Mutual information ranking
    mi_scores = mutual_info_classif(X_eng[kept_vt_cols], y_int, random_state=42)
    imp_df = (
        pd.DataFrame(
            {
                "feature": kept_vt_cols,
                "variance": X_eng[kept_vt_cols].var().round(4).values,
                "mutual_info": np.round(mi_scores, 4),
                "is_engineered": [c not in RAW_FEATURES for c in kept_vt_cols],
            }
        )
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    top8_cols = imp_df["feature"].head(8).tolist()
    top12_cols = imp_df["feature"].head(12).tolist()

    X_raw_s = StandardScaler().fit_transform(X_raw)
    X_eng_s = StandardScaler().fit_transform(X_eng)
    X_top8_s = StandardScaler().fit_transform(X_eng[top8_cols])

    pca_full = PCA(random_state=42).fit(X_eng_s)
    n_pca = min(10, X_eng_s.shape[1])
    cum_var = np.cumsum(pca_full.explained_variance_ratio_[:n_pca])
    pca_df = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, n_pca + 1)],
            "explained_variance_ratio": np.round(pca_full.explained_variance_ratio_[:n_pca], 4),
            "cumulative_variance": np.round(cum_var, 4),
        }
    )
    pca_df.to_csv(OUTPUT_DIR / "pca_variance.csv", index=False)

    X_pca_5 = PCA(n_components=5, random_state=42).fit_transform(X_eng_s)

    metrics_df = pd.DataFrame(
        [
            eval_set(X_raw_s, y_str, "Raw Features (17)"),
            eval_set(X_eng_s, y_str, "Raw + Engineered (25)"),
            eval_set(X_top8_s, y_str, "Top-8 MI Selected"),
            eval_set(X_pca_5, y_str, "PCA (5 Components)"),
        ]
    )
    metrics_df.to_csv(OUTPUT_DIR / "selection_clustering_metrics.csv", index=False)

    plot_correlation_heatmap(X_eng, top12_cols, OUTPUT_DIR)
    plot_selection_and_pca(imp_df, pca_df, metrics_df, OUTPUT_DIR)

    print("Top 10 Features by Mutual Information:")
    print(imp_df.head(10).to_string(index=False))
    print("\nFeature Selection & PCA Clustering Metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
