"""Plotting utilities for Module 09: Reading and Writing Multiple File Formats."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_format_benchmark(bench_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot file sizes and silhouette consistency across formats."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    bars = axes[0].bar(bench_df["format"], bench_df["file_size_kb"], color="#457B9D")
    axes[0].set_title("File Size (KB) by Format")
    axes[0].set_ylabel("Size (KB)")
    for bar, val in zip(bars, bench_df["file_size_kb"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    bars2 = axes[1].bar(bench_df["format"], bench_df["kmeans_silhouette"], color="#2A9D8F")
    axes[1].set_title("K-Means Silhouette Consistency (k=4)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_ylim(0, max(bench_df["kmeans_silhouette"].max() * 1.3, 0.1))
    for bar, val in zip(bars2, bench_df["kmeans_silhouette"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Module 09: Storage Size & Clustering Consistency Across File Formats", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "format_benchmark.png", dpi=150)
    plt.close(fig)


def plot_read_write_time(bench_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot write and read latency (ms) across formats."""
    melted = bench_df.melt(
        id_vars="format",
        value_vars=["write_time_ms", "read_time_ms"],
        var_name="operation",
        value_name="time_ms",
    )
    fig, ax = plt.subplots(figsize=(9.5, 5))
    sns.barplot(data=melted, x="format", y="time_ms", hue="operation", palette=["#E76F51", "#2A9D8F"], ax=ax)
    ax.set_title("Module 09: Write vs Read Time (ms) Across File Formats")
    ax.set_ylabel("Time (ms)")
    ax.set_xlabel("File Format")
    fig.tight_layout()
    fig.savefig(output_dir / "format_read_write_time.png", dpi=150)
    plt.close(fig)
