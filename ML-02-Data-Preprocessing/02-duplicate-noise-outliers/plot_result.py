"""Plotting utilities for Module 02: Duplicates, Noise, and Outliers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_outlier_boxplots(
    raw_df: pd.DataFrame,
    clipped_df: pd.DataFrame,
    cols: list[str],
    output_dir: Path,
) -> None:
    """Compare feature distributions before and after IQR clipping."""
    fig, axes = plt.subplots(2, len(cols), figsize=(15, 7))
    for i, col in enumerate(cols):
        sns.boxplot(y=raw_df[col], ax=axes[0, i], color="#E76F51")
        axes[0, i].set_title(f"Raw: {col}", fontsize=10)
        axes[0, i].set_xlabel("")

        sns.boxplot(y=clipped_df[col], ax=axes[1, i], color="#2A9D8F")
        axes[1, i].set_title(f"Clipped: {col}", fontsize=10)
        axes[1, i].set_xlabel("")

    fig.suptitle("Module 02: Outlier Detection & IQR Clipping on EEG/Demographic Features", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "outlier_boxplots.png", dpi=150)
    plt.close(fig)


def plot_clustering_before_after(
    pca_raw: np.ndarray,
    labels_raw: np.ndarray,
    pca_clean: np.ndarray,
    labels_clean: np.ndarray,
    dist_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Show PCA scatter before/after denoising and distance metric silhouette comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].scatter(pca_raw[:, 0], pca_raw[:, 1], c=labels_raw, cmap="tab10", s=22, alpha=0.75)
    axes[0].set_title("K-Means Before Outlier Removal")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")

    axes[1].scatter(pca_clean[:, 0], pca_clean[:, 1], c=labels_clean, cmap="tab10", s=22, alpha=0.75)
    axes[1].set_title("K-Means After Dedup + IQR Clip")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")

    bars = axes[2].bar(dist_df["distance_metric"], dist_df["silhouette"], color=["#457B9D", "#2A9D8F", "#8D5A97"])
    axes[2].set_title("Silhouette by Distance Metric (Cleaned)")
    axes[2].set_ylabel("Silhouette Score")
    axes[2].set_ylim(0, max(dist_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(bars, dist_df["silhouette"]):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_dir / "clustering_before_after_outliers.png", dpi=150)
    plt.close(fig)
