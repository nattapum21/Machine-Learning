"""Plotting utilities for Module 04: Encoding DEAP Metadata & Categorical Features."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def plot_categorical_distributions(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot cleaned categorical distributions for DEAP metadata."""
    cols = ["stimulus_genre", "electrode_quality", "dominant_region", "emotion_label"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, cols):
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, hue=col, legend=False, palette="Set2", ax=ax)
        ax.set_title(f"Distribution of {col}")
        ax.tick_params(axis="x", rotation=18)
        ax.set_xlabel("")
        ax.set_ylabel("Epochs")
    fig.suptitle("Module 04: Cleaned DEAP EEG Metadata & Quadrant Distributions", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "categorical_distributions.png", dpi=150)
    plt.close(fig)


def plot_encoding_comparison(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    """Compare EEG clustering and classification metrics across encoding approaches."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))
    specs = [
        ("silhouette", "K-Means Silhouette (k=4)", "#2A9D8F"),
        ("clf_accuracy", "LogReg CV Accuracy (No Affect Leak)", "#457B9D"),
        ("clf_macro_f1", "LogReg CV Macro F1", "#8D5A97"),
    ]
    for ax, (col, title, color) in zip(axes, specs):
        bars = ax.bar(metrics_df["encoding_method"], metrics_df[col], color=color)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
        ax.set_ylim(0, max(metrics_df[col].max() * 1.2, 0.1))
        for bar, val in zip(bars, metrics_df[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Module 04: Impact of Categorical Encoding on EEG Emotion Clustering & Classification", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "encoding_comparison.png", dpi=150)
    plt.close(fig)
