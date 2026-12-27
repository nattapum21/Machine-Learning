"""Plotting utilities for Module 10: End-to-End DEAP EEG Cleaning & Clustering Pipeline."""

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
    """Visualize epochs, duplicates, and missing sensor cells across cleaning steps."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(cleaning_log["step"], cleaning_log["rows"], marker="o", color="#457B9D", linewidth=2)
    axes[0].set_title("EEG Epoch Count Through Cleaning Pipeline")
    axes[0].set_ylabel("Epochs")
    axes[0].tick_params(axis="x", rotation=22)

    bars = axes[1].bar(cleaning_log["step"], cleaning_log["missing_cells"], color="#E76F51")
    axes[1].set_title("Remaining Missing Cells")
    axes[1].set_ylabel("Missing Cells")
    axes[1].tick_params(axis="x", rotation=22)
    for bar, val in zip(bars, cleaning_log["missing_cells"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(val)}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Module 10: End-to-End DEAP EEG Cleaning Quality Progress", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "cleaning_quality_overview.png", dpi=150)
    plt.close(fig)


def plot_final_clusters(
    pca_xy: np.ndarray,
    km_labels: np.ndarray,
    df_clean: pd.DataFrame,
    algo_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot PCA clusters, DEAP Circumplex (Valence vs Arousal), algorithm & distance benchmarks."""
    y_true = df_clean["emotion_label"].reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))

    sc0 = axes[0, 0].scatter(pca_xy[:, 0], pca_xy[:, 1], c=km_labels, cmap="Set1", s=22, alpha=0.8)
    axes[0, 0].set_title("Cleaned 32ch EEG: K-Means Clusters (PCA 2D)")
    axes[0, 0].set_xlabel("PC1")
    axes[0, 0].set_ylabel("PC2")
    cbar = fig.colorbar(sc0, ax=axes[0, 0], ticks=[0, 1, 2, 3])
    cbar.set_label("Cluster ID")

    # Russell's Circumplex Model (Valence vs Arousal colored by K-Means cluster!)
    for emo in sorted(y_true.unique()):
        mask = y_true.values == emo
        axes[0, 1].scatter(df_clean.loc[mask, "valence"], df_clean.loc[mask, "arousal"], label=emo, s=22, alpha=0.75)
    axes[0, 1].axvline(5.0, color="gray", linestyle="--", linewidth=1)
    axes[0, 1].axhline(5.0, color="gray", linestyle="--", linewidth=1)
    axes[0, 1].set_title("DEAP Russell's Circumplex (Valence vs Arousal)")
    axes[0, 1].set_xlabel("Valence (1-9)")
    axes[0, 1].set_ylabel("Arousal (1-9)")
    axes[0, 1].legend(fontsize=8)

    b1 = axes[1, 0].bar(algo_df["algorithm"], algo_df["silhouette"], color="#2A9D8F")
    axes[1, 0].set_title("Algorithm Benchmark (Silhouette Score)")
    axes[1, 0].tick_params(axis="x", rotation=15)
    axes[1, 0].set_ylim(0, max(algo_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(b1, algo_df["silhouette"]):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    b2 = axes[1, 1].bar(dist_df["distance_metric"], dist_df["silhouette"], color="#8D5A97")
    axes[1, 1].set_title("Distance Metric Benchmark (Silhouette Score)")
    axes[1, 1].set_ylim(0, max(dist_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(b2, dist_df["silhouette"]):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Module 10: Final Cleaned DEAP 32-Channel EEG Clustering & Evaluation", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "final_cluster_comparison.png", dpi=150)
    plt.close(fig)
