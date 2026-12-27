"""Plotting utilities for 01-eeg-classification (no mindmap)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree

sns.set_theme(style="whitegrid", palette="muted")


def save_workflow_flowchart(output_dir: Path) -> None:
    """Save a linear left-to-right EEG Decision Tree workflow flowchart."""
    fig, ax = plt.subplots(figsize=(13.2, 3.0))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    steps = [
        (0.25, "#1D3557", "1. EEG Input", "Tabular or Ch×Time\nCSV / Fallback"),
        (2.40, "#457B9D", "2. Dedup & Split", "Stratified 80/20\n(Zero Leakage)"),
        (4.55, "#2A9D8F", "3. Preprocess", "Median Impute +\nIQR Clip (Train Fit)"),
        (6.70, "#2B9348", "4. Select & Scale", "Top-K MI +\nStandardScaler"),
        (8.85, "#E9C46A", "5. DT & Pruning", "Gini/Entropy, Depth,\nCCP Alpha (5-Fold CV)"),
        (11.00, "#E76F51", "6. Evaluate", "Acc/Prec/Rec/F1,\nRMSE, AUC & Charts"),
    ]
    for x, color, title, body in steps:
        fg = "#1A1A1A" if color == "#E9C46A" else "white"
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.7), 1.9, 1.45,
                boxstyle="round,pad=0.05,rounding_size=0.14",
                facecolor=color, edgecolor="#222222", linewidth=1.2,
            )
        )
        ax.text(x + 0.95, 1.70, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=fg)
        ax.text(x + 0.95, 1.12, body, ha="center", va="center", fontsize=8.0, color=fg, linespacing=1.3)

    for x in (2.20, 4.35, 6.50, 8.65, 10.80):
        ax.add_patch(
            FancyArrowPatch(
                (x, 1.42), (x + 0.16, 1.42),
                arrowstyle="-|>,head_length=5,head_width=3.8",
                color="#264653", linewidth=1.8,
            )
        )

    ax.set_title("EEG Emotion & Arousal Classification Pipeline (Decision Tree)", fontsize=12.5, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(output_dir / "workflow_flowchart.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_confusion_matrix(
    panels: list[tuple[str, np.ndarray, list[str]]],
    output_dir: Path,
) -> None:
    """Save side-by-side Confusion Matrix heatmaps (Baseline, Tuned, Binary)."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (title, cm, labels) in zip(axes, panels):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels,
            cbar=False, linewidths=0.6, linecolor="white", ax=ax,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Decision Tree Confusion Matrix Comparison (Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_decision_tree(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    output_dir: Path,
    max_display_depth: int = 4,
) -> None:
    """Save readable Decision Tree diagram PNG (physical units)."""
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        impurity=True,
        max_depth=max_display_depth,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        f"Best Tuned Decision Tree (criterion={clf.criterion}, depth={clf.get_depth()}, "
        f"leaves={clf.get_n_leaves()}, nodes={clf.tree_.node_count})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "decision_tree.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_depth_curve(depth_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot bias-variance tradeoff (F1 and RMSE vs max_depth)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    x = np.arange(len(depth_df))
    labels = depth_df["max_depth"].tolist()

    axes[0].plot(x, depth_df["train_f1"], marker="o", color="#E76F51", linewidth=2, label="Train Macro F1")
    axes[0].plot(x, depth_df["cv_f1_mean"], marker="s", color="#457B9D", linewidth=2, label="5-Fold CV Macro F1")
    axes[0].fill_between(
        x,
        depth_df["cv_f1_mean"] - depth_df["cv_f1_std"],
        depth_df["cv_f1_mean"] + depth_df["cv_f1_std"],
        color="#457B9D", alpha=0.14,
    )
    axes[0].plot(x, depth_df["test_f1"], marker="^", color="#2A9D8F", linewidth=2, label="Test Macro F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20)
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Macro F1-score")
    axes[0].set_title("Bias-Variance Tradeoff vs max_depth")
    axes[0].set_ylim(0.35, 1.05)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(x, depth_df["test_rmse"], marker="o", color="#8D5A97", linewidth=2, label="Test Label RMSE")
    axes[1].plot(x, depth_df["n_leaves"] / depth_df["n_leaves"].max(), linestyle="--",
                 marker="x", color="#F4A261", linewidth=1.6, label="Normalized Leaves")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20)
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("RMSE / Normalized Complexity")
    axes[1].set_title("Test RMSE & Tree Size vs max_depth")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Decision Tree Complexity, Pruning & Generalization", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "depth_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(imp_df: pd.DataFrame, output_dir: Path, top_k: int = 12) -> None:
    """Compare Decision Tree impurity decrease vs Mutual Information scores."""
    top_tree = imp_df.sort_values("tree_importance", ascending=False).head(top_k).iloc[::-1]
    top_mi = imp_df.sort_values("mutual_info", ascending=False).head(top_k).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    axes[0].barh(top_tree["feature"], top_tree["tree_importance"], color="#457B9D")
    axes[0].set_title(f"Top-{top_k} Decision Tree Split Importance")
    axes[0].set_xlabel("Normalized Impurity Decrease")

    axes[1].barh(top_mi["feature"], top_mi["mutual_info"], color="#2A9D8F")
    axes[1].set_title(f"Top-{top_k} Mutual Information (Train Only)")
    axes[1].set_xlabel("Mutual Information Score")

    fig.suptitle("EEG Feature Importance & Selection Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
