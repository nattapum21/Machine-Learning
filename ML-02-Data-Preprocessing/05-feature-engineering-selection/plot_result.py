"""Plotting utilities for Module 05: Feature Engineering and Selection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_correlation_heatmap(df_eng: pd.DataFrame, top_cols: list[str], output_dir: Path) -> None:
    """Save Pearson correlation heatmap of top raw and engineered features."""
    corr = df_eng[top_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Module 05: Correlation Heatmap of Top EEG & Engineered Features")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def plot_selection_and_pca(
    imp_df: pd.DataFrame,
    pca_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot Mutual Information feature ranking, PCA explained variance, and clustering comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    top_imp = imp_df.head(12).sort_values("mutual_info", ascending=True)
    axes[0].barh(top_imp["feature"], top_imp["mutual_info"], color="#457B9D")
    axes[0].set_title("Top 12 Features by Mutual Information")
    axes[0].set_xlabel("Mutual Info Score")

    axes[1].bar(pca_df["component"], pca_df["explained_variance_ratio"] * 100, alpha=0.7, color="#2A9D8F", label="Individual (%)")
    axes[1].plot(pca_df["component"], pca_df["cumulative_variance"] * 100, marker="o", color="#E76F51", label="Cumulative (%)")
    axes[1].axhline(90, color="gray", linestyle="--", linewidth=1, label="90% threshold")
    axes[1].set_title("PCA Explained Variance")
    axes[1].set_xlabel("Principal Component")
    axes[1].set_ylabel("Variance (%)")
    axes[1].legend(fontsize=8)

    bars = axes[2].bar(metrics_df["feature_set"], metrics_df["silhouette"], color="#8D5A97")
    axes[2].set_title("K-Means Silhouette by Feature Set")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].set_ylim(0, max(metrics_df["silhouette"].max() * 1.25, 0.1))
    for bar, val in zip(bars, metrics_df["silhouette"]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "feature_selection_pca.png", dpi=150)
    plt.close(fig)
