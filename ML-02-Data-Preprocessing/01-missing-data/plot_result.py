"""Plotting utilities for Module 01: Missing EEG Channels & Sensor Data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_missing_heatmap(df: pd.DataFrame, missing_summary: pd.DataFrame, output_dir: Path) -> None:
    """Plot missingness pattern across columns with missing values."""
    miss_cols = missing_summary[missing_summary["missing_count"] > 0]["column"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.heatmap(df[miss_cols].isna(), cbar=False, yticklabels=False, cmap="viridis", ax=axes[0])
    axes[0].set_title("Dropped EEG Channels / Missing Cells (Yellow = Missing)")
    axes[0].set_xlabel("Columns with Missing Values")
    axes[0].set_ylabel("EEG Epoch Rows")
    axes[0].tick_params(axis="x", rotation=40)

    top_miss = missing_summary[missing_summary["missing_count"] > 0].sort_values("missing_pct", ascending=True)
    axes[1].barh(top_miss["column"], top_miss["missing_pct"], color="#4C72B0")
    axes[1].set_title("Missing Percentage by Column (%)")
    axes[1].set_xlabel("Missing (%)")
    for i, val in enumerate(top_miss["missing_pct"]):
        axes[1].text(val + 0.12, i, f"{val:.2f}%", va="center", fontsize=8)

    fig.suptitle("Module 01: DEAP EEG Missing Sensor & Metadata Analysis", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "missing_heatmap.png", dpi=150)
    plt.close(fig)


def plot_imputation_comparison(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    """Compare K-Means (k=4) metrics on DEAP emotion quadrants across imputation strategies."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    specs = [
        ("silhouette", "Silhouette Score (Higher is Better)", "#2A9D8F"),
        ("davies_bouldin", "Davies-Bouldin Index (Lower is Better)", "#E76F51"),
        ("calinski_harabasz", "Calinski-Harabasz Index (Higher is Better)", "#457B9D"),
        ("macro_f1", "DEAP Quadrant Macro F1 (Higher is Better)", "#8D5A97"),
    ]
    for ax, (col, title, color) in zip(axes.flat, specs):
        bars = ax.bar(metrics_df["strategy"], metrics_df[col], color=color, alpha=0.9)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, max(metrics_df[col].max() * 1.2, 0.1))
        for bar, val in zip(bars, metrics_df[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Module 01: Impact of Missing-Data Imputation on 32-Channel EEG Clustering", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "imputation_comparison.png", dpi=150)
    plt.close(fig)
