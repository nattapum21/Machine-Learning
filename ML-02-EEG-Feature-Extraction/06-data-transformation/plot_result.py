"""Plotting utilities for Module 06: Spectral Band Power & Impedance Transformation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_transformation_distributions(transformed_dfs: dict[str, pd.DataFrame], focus_cols: list[str], output_dir: Path) -> None:
    """Compare histogram shapes of skewed PSD band powers before/after transforms."""
    methods = ["Raw", "Log1p", "Yeo-Johnson", "Quantile (Normal)"]
    fig, axes = plt.subplots(len(focus_cols), len(methods), figsize=(15, 8))
    for r, col in enumerate(focus_cols):
        for c, method in enumerate(methods):
            ax = axes[r, c]
            sns.histplot(transformed_dfs[method][col], bins=24, kde=True, ax=ax, color="#2A9D8F")
            if r == 0:
                ax.set_title(method, fontsize=11)
            skew_val = transformed_dfs[method][col].skew()
            ax.text(0.95, 0.88, f"skew={skew_val:.2f}", transform=ax.transAxes, ha="right", fontsize=8, bbox={"boxstyle": "round", "fc": "white", "alpha": 0.7})
            ax.set_ylabel(col if c == 0 else "")
            ax.set_xlabel("")
    fig.suptitle("Module 06: Skewness Reduction on DEAP EEG Spectral Band Powers & Impedance", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "transformation_distributions.png", dpi=150)
    plt.close(fig)


def plot_transformation_metrics(skew_df: pd.DataFrame, metrics_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot mean absolute skewness and K-Means clustering metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    mean_abs_skew = skew_df.set_index("feature").abs().mean()
    b0 = axes[0].bar(mean_abs_skew.index, mean_abs_skew.values, color="#E76F51")
    axes[0].set_title("Mean |Skewness| (Lower is More Symmetric)")
    axes[0].tick_params(axis="x", rotation=22)
    for bar, val in zip(b0, mean_abs_skew.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    b1 = axes[1].bar(metrics_df["transform"], metrics_df["silhouette"], color="#2A9D8F")
    axes[1].set_title("K-Means Silhouette Score (k=4)")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].set_ylim(0, max(metrics_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(b1, metrics_df["silhouette"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    b2 = axes[2].bar(metrics_df["transform"], metrics_df["calinski_harabasz"], color="#457B9D")
    axes[2].set_title("Calinski-Harabasz Index (Higher is Better)")
    axes[2].tick_params(axis="x", rotation=22)
    axes[2].set_ylim(0, max(metrics_df["calinski_harabasz"].max() * 1.25, 1.0))
    for bar, val in zip(b2, metrics_df["calinski_harabasz"]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "transformation_metrics.png", dpi=150)
    plt.close(fig)
