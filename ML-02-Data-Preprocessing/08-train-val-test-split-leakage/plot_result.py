"""Plotting utilities for Module 08: Train/Validation/Test Split and Data Leakage."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_split_comparison(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    """Compare Accuracy, Macro F1, and Silhouette across split & leakage scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    x = np.arange(len(metrics_df))
    w = 0.25
    axes[0].bar(x - w, metrics_df["test_accuracy"], width=w, label="Test Accuracy", color="#457B9D")
    axes[0].bar(x, metrics_df["test_macro_f1"], width=w, label="Test Macro F1", color="#2A9D8F")
    axes[0].bar(x + w, metrics_df["val_accuracy"], width=w, label="Val Accuracy", color="#E9C46A")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_df["scenario"], rotation=16, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Classification Performance: Leakage vs Proper Split")
    axes[0].legend(fontsize=8)

    bars = axes[1].bar(metrics_df["scenario"], metrics_df["kmeans_test_silhouette"], color="#8D5A97")
    axes[1].set_title("K-Means Test Silhouette Score (k=4)")
    axes[1].tick_params(axis="x", rotation=16)
    axes[1].set_ylim(0, max(metrics_df["kmeans_test_silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(bars, metrics_df["kmeans_test_silhouette"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Module 08: Stratified Split, Subject-Wise Split & Data Leakage Analysis", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "split_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix_test(
    cm: np.ndarray,
    class_names: list[str],
    output_dir: Path,
) -> None:
    """Plot confusion matrix on the held-out test set (no-leakage pipeline)."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Module 08: Test Confusion Matrix (Proper Pipeline, No Leakage)")
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)
