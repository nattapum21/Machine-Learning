"""Plotting utilities for Module 03: Scaling & Normalization on 32ch EEG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_scaling_distributions(scaled_dict: dict[str, pd.DataFrame], focus_cols: list[str], output_dir: Path) -> None:
    """Compare distributions across scaling methods for key EEG features."""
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
    fig.suptitle("Module 03: DEAP EEG Electrode, Band Power & Impedance Scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "scaling_distributions.png", dpi=150)
    plt.close(fig)


def plot_metrics_and_elbow(metrics_df: pd.DataFrame, k_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot scaler clustering performance and Silhouette k-selection curve."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    b0 = axes[0].bar(metrics_df["scaler"], metrics_df["silhouette"], color="#2A9D8F")
    axes[0].set_title("Silhouette Score by Scaler (k=4)")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].set_ylim(0, max(metrics_df["silhouette"].max() * 1.2, 0.1))
    for bar, val in zip(b0, metrics_df["silhouette"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    b1 = axes[1].bar(metrics_df["scaler"], metrics_df["macro_f1"], color="#8D5A97")
    axes[1].set_title("DEAP Quadrant Macro F1 by Scaler")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].set_ylim(0, max(metrics_df["macro_f1"].max() * 1.2, 0.1))
    for bar, val in zip(b1, metrics_df["macro_f1"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    axes[2].plot(k_df["k"], k_df["silhouette_standard"], marker="o", color="#2A9D8F", label="StandardScaler")
    axes[2].plot(k_df["k"], k_df["silhouette_unscaled"], marker="s", color="#E76F51", label="Unscaled (Impedance dominates)")
    axes[2].set_title("Silhouette Score vs Number of Clusters (k)")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("Silhouette Score")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "scaling_metrics_and_elbow.png", dpi=150)
    plt.close(fig)
