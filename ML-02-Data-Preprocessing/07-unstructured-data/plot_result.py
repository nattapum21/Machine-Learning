"""Plotting utilities for Module 07: Unstructured Text Data Processing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_similarity_comparison(
    cos_sim: np.ndarray,
    euc_dist: np.ndarray,
    output_dir: Path,
) -> None:
    """Plot Cosine similarity and Euclidean distance heatmaps for sample text notes."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.heatmap(cos_sim, cmap="viridis", vmin=0, vmax=1, ax=axes[0], cbar_kws={"label": "Cosine Similarity"})
    axes[0].set_title("Cosine Similarity (First 24 Notes)")
    axes[0].set_xlabel("Note Index")
    axes[0].set_ylabel("Note Index")

    sns.heatmap(euc_dist, cmap="magma_r", ax=axes[1], cbar_kws={"label": "Euclidean Distance"})
    axes[1].set_title("Euclidean Distance (First 24 Notes)")
    axes[1].set_xlabel("Note Index")
    axes[1].set_ylabel("Note Index")

    fig.suptitle("Module 07: Distance & Similarity Metrics on TF-IDF Observation Notes", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "cosine_vs_euclidean_similarity.png", dpi=150)
    plt.close(fig)


def plot_tfidf_clusters(
    coords_2d: np.ndarray,
    cluster_labels: np.ndarray,
    emotion_labels: pd.Series,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Visualize SVD projection of TF-IDF vectors and compare text vs combined clustering."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sc1 = axes[0].scatter(coords_2d[:, 0], coords_2d[:, 1], c=cluster_labels, cmap="tab10", s=24, alpha=0.8)
    axes[0].set_title("TF-IDF Notes (SVD 2D) - K-Means Clusters")
    axes[0].set_xlabel("Component 1")
    axes[0].set_ylabel("Component 2")
    fig.colorbar(sc1, ax=axes[0], label="Cluster")

    emotions = sorted(emotion_labels.unique())
    for emo in emotions:
        mask = emotion_labels.values == emo
        axes[1].scatter(coords_2d[mask, 0], coords_2d[mask, 1], label=emo, s=22, alpha=0.75)
    axes[1].set_title("TF-IDF Notes (SVD 2D) - Ground-Truth Emotion")
    axes[1].set_xlabel("Component 1")
    axes[1].set_ylabel("Component 2")
    axes[1].legend(fontsize=8)

    bars = axes[2].bar(metrics_df["representation"], metrics_df["macro_f1"], color=["#457B9D", "#2A9D8F", "#8D5A97"])
    axes[2].set_title("Mapped Emotion Macro F1")
    axes[2].tick_params(axis="x", rotation=18)
    axes[2].set_ylim(0, max(metrics_df["macro_f1"].max() * 1.25, 0.1))
    for bar, val in zip(bars, metrics_df["macro_f1"]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "tfidf_cluster_projection.png", dpi=150)
    plt.close(fig)
