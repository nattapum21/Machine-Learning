"""Plotting utilities for Module 10: End-to-End Data Cleaning & Clustering Benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_cleaning_overview(cleaning_log: pd.DataFrame, output_dir: Path) -> None:
    """Visualize missing values, duplicates, and row counts across cleaning steps."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(cleaning_log["step"], cleaning_log["rows"], marker="o", color="#457B9D", linewidth=2)
    axes[0].set_title("Row Count Through Cleaning Pipeline")
    axes[0].set_ylabel("Rows")
    axes[0].tick_params(axis="x", rotation=22)

    bars = axes[1].bar(cleaning_log["step"], cleaning_log["missing_cells"], color="#E76F51")
    axes[1].set_title("Remaining Missing Cells")
    axes[1].set_ylabel("Missing Cells")
    axes[1].tick_params(axis="x", rotation=22)
    for bar, val in zip(bars, cleaning_log["missing_cells"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(val)}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Module 10: End-to-End Data Cleaning Quality Progress", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "cleaning_quality_overview.png", dpi=150)
    plt.close(fig)


def plot_final_clusters(
    pca_xy: np.ndarray,
    km_labels: np.ndarray,
    y_true: pd.Series,
    algo_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Show final PCA clusters, ground-truth emotion, algorithm & distance benchmarks."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))

    sc0 = axes[0, 0].scatter(pca_xy[:, 0], pca_xy[:, 1], c=km_labels, cmap="tab10", s=24, alpha=0.8)
    axes[0, 0].set_title("Cleaned Data: K-Means Clusters (PCA 2D)")
    axes[0, 0].set_xlabel("PC1")
    axes[0, 0].set_ylabel("PC2")
    fig.colorbar(sc0, ax=axes[0, 0], label="Cluster")

    for emo in sorted(y_true.unique()):
        mask = y_true.values == emo
        axes[0, 1].scatter(pca_xy[mask, 0], pca_xy[mask, 1], label=emo, s=22, alpha=0.75)
    axes[0, 1].set_title("Cleaned Data: Ground-Truth Emotion (PCA 2D)")
    axes[0, 1].set_xlabel("PC1")
    axes[0, 1].set_ylabel("PC2")
    axes[0, 1].legend(fontsize=8)

    bars1 = axes[1, 0].bar(algo_df["algorithm"], algo_df["silhouette"], color="#2A9D8F")
    axes[1, 0].set_title("Algorithm Benchmark (Silhouette Score)")
    axes[1, 0].tick_params(axis="x", rotation=15)
    axes[1, 0].set_ylim(0, max(algo_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(bars1, algo_df["silhouette"]):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    bars2 = axes[1, 1].bar(dist_df["distance_metric"], dist_df["silhouette"], color="#8D5A97")
    axes[1, 1].set_title("Distance Metric Benchmark (Silhouette Score)")
    axes[1, 1].set_ylim(0, max(dist_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(bars2, dist_df["silhouette"]):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Module 10: Final Cleaned EEG Dataset Clustering & Metric Evaluation", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "final_cluster_comparison.png", dpi=150)
    plt.close(fig)
