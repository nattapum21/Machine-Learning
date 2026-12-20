"""Plotting utilities for Module 03: Feature Scaling and Normalization."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_scaling_distributions(
    scaled_dict: dict[str, pd.DataFrame],
    focus_cols: list[str],
    output_dir: Path,
) -> None:
    """Compare distributions of key features across scaling methods."""
    methods = ["Unscaled", "StandardScaler", "MinMaxScaler", "RobustScaler"]
    fig, axes = plt.subplots(len(focus_cols), len(methods), figsize=(15, 7.5))

    for r, col in enumerate(focus_cols):
        for c, method in enumerate(methods):
            ax = axes[r, c]
            sns.histplot(scaled_dict[method][col], bins=24, kde=True, ax=ax, color="#457B9D")
            if r == 0:
                ax.set_title(method, fontsize=11)
            ax.set_ylabel(col if c == 0 else "")
            ax.set_xlabel("")

    fig.suptitle("Module 03: Feature Distributions Before and After Scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "scaling_distributions.png", dpi=150)
    plt.close(fig)


def plot_metrics_and_elbow(
    metrics_df: pd.DataFrame,
    k_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot scaler clustering performance and Elbow/Silhouette k-selection curve."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    bars = axes[0].bar(metrics_df["scaler"], metrics_df["silhouette"], color="#2A9D8F")
    axes[0].set_title("Silhouette Score by Scaler (k=4)")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].set_ylim(0, max(metrics_df["silhouette"].max() * 1.2, 0.1))
    for bar, val in zip(bars, metrics_df["silhouette"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    bars2 = axes[1].bar(metrics_df["scaler"], metrics_df["macro_f1"], color="#8D5A97")
    axes[1].set_title("Mapped Emotion Macro F1 by Scaler")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].set_ylim(0, max(metrics_df["macro_f1"].max() * 1.2, 0.1))
    for bar, val in zip(bars2, metrics_df["macro_f1"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax_k = axes[2]
    ax_k.plot(k_df["k"], k_df["silhouette_standard"], marker="o", color="#2A9D8F", label="StandardScaler")
    ax_k.plot(k_df["k"], k_df["silhouette_unscaled"], marker="s", color="#E76F51", label="Unscaled")
    ax_k.set_title("Silhouette Score vs Number of Clusters (k)")
    ax_k.set_xlabel("k")
    ax_k.set_ylabel("Silhouette Score")
    ax_k.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "scaling_metrics_and_elbow.png", dpi=150)
    plt.close(fig)
