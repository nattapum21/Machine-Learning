"""Minimal, clean Decision Tree plots for 01-eeg-classification."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree

sns.set_theme(style="whitegrid")


def save_workflow_flowchart(output_dir: Path) -> None:
    """Save a simple left-to-right EEG Decision Tree workflow flowchart."""
    fig, ax = plt.subplots(figsize=(12.5, 2.8))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 2.8)
    ax.axis("off")

    steps = [
        (0.3, "#1D3557", "1. EEG Input", "Local CSV or\nSynthetic Fallback"),
        (2.7, "#457B9D", "2. Split", "Stratified 80/20\n(Leak-Free)"),
        (5.1, "#2A9D8F", "3. Preprocess", "Median Impute\n(Train Fit Only)"),
        (7.5, "#E9C46A", "4. Decision Tree", "Gini, max_depth=4\nFit on Train"),
        (9.9, "#E76F51", "5. Evaluate", "Metrics CSV &\nPlots in outputs/"),
    ]
    for x, color, title, body in steps:
        fg = "#1A1A1A" if color == "#E9C46A" else "white"
        ax.add_patch(FancyBboxPatch((x, 0.7), 2.0, 1.35, boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor=color, edgecolor="#222222", linewidth=1.2))
        ax.text(x + 1.0, 1.62, title, ha="center", va="center", fontsize=10, fontweight="bold", color=fg)
        ax.text(x + 1.0, 1.08, body, ha="center", va="center", fontsize=8.3, color=fg)

    for x in (2.36, 4.76, 7.16, 9.56):
        ax.add_patch(FancyArrowPatch((x, 1.38), (x + 0.28, 1.38), arrowstyle="-|>,head_length=6,head_width=4",
                                     color="#264653", linewidth=1.8))

    ax.set_title("EEG Classification Workflow (Decision Tree)", fontsize=12.5, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(output_dir / "workflow_flowchart.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], output_dir: Path) -> None:
    """Save Confusion Matrix heatmap PNG."""
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, cbar=False, linewidths=0.6, linecolor="white", ax=ax)
    ax.set_title("Decision Tree Confusion Matrix (Test Set)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_decision_tree(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    output_dir: Path,
) -> None:
    """Save Decision Tree diagram PNG."""
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        impurity=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        f"Decision Tree Classifier (criterion={clf.criterion}, depth={clf.get_depth()}, leaves={clf.get_n_leaves()})",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "decision_tree.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
