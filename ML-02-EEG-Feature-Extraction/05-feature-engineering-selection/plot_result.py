"""Plotting utilities for Module 05: DEAP EEG Feature Extraction & Selection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_correlation_heatmap(df_eng: pd.DataFrame, top_cols: list[str], output_dir: Path) -> None:
    """Save Pearson correlation heatmap of top extracted EEG features."""
    corr = df_eng[top_cols].corr()
    fig, ax = plt.subplots(figsize=(11.5, 8.8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Module 05: Correlation Heatmap of Top DEAP EEG & Extracted Features")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def plot_selection_and_pca(
    imp_df: pd.DataFrame,
    pca_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot Mutual Information ranking, PCA variance, and clustering performance."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))

    top_imp = imp_df.head(14).sort_values("mutual_info", ascending=True)
    colors = ["#E76F51" if eng else "#457B9D" for eng in top_imp["is_engineered"]]
    axes[0].barh(top_imp["feature"], top_imp["mutual_info"], color=colors)
    axes[0].set_title("Top 14 Features by MI (Coral = Extracted)")
    axes[0].set_xlabel("Mutual Info Score")

    axes[1].bar(pca_df["component"], pca_df["explained_variance_ratio"] * 100, alpha=0.72, color="#2A9D8F", label="Individual (%)")
    axes[1].plot(pca_df["component"], pca_df["cumulative_variance"] * 100, marker="o", color="#E76F51", label="Cumulative (%)")
    axes[1].axhline(80, color="gray", linestyle="--", linewidth=1, label="80% threshold")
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
