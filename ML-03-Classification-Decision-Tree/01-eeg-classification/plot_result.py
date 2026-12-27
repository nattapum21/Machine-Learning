"""Plotting utilities for 01-eeg-classification (Flowchart, Confusion Matrix, Decision Tree, Metrics)."""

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


def plot_workflow_flowchart(output_dir: Path, is_synthetic: bool) -> None:
    """Create a clean horizontal-wrapped flowchart diagram of the EEG Decision Tree pipeline."""
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    data_subtitle = "Local Kaggle EEG CSV or\nSynthetic 32ch Fallback" if is_synthetic else "Local Labeled EEG CSV\n(32ch + Band Powers)"

    # Row 1 (left -> right)
    row1 = [
        (0.5, 4.4, 2.8, 1.5, "#1D3557", "1. Input EEG Data", data_subtitle),
        (3.9, 4.4, 2.8, 1.5, "#457B9D", "2. Deduplicate & Split", "Drop Duplicates + Leak-Free\nSubject-Wise / Stratified Split"),
        (7.3, 4.4, 2.8, 1.5, "#2A9D8F", "3. Preprocessing", "Median Imputation +\nIQR Artifact Clipping (Train Fit)"),
        (10.7, 4.4, 2.8, 1.5, "#2B9348", "4. Features & Scaling", "EEG Domain Features (FAA, DE,\nRatios) + MI + StandardScaler"),
    ]
    # Row 2 (right -> left)
    row2 = [
        (10.7, 1.4, 2.8, 1.5, "#E9C46A", "5. Decision Tree Model", "Multi-Class (4 Emotions) &\nBinary (High vs Low Arousal)"),
        (7.3, 1.4, 2.8, 1.5, "#F4A261", "6. Tuning & Pruning", "Gini vs Entropy, max_depth,\nCost-Complexity (ccp_alpha)"),
        (3.9, 1.4, 2.8, 1.5, "#E76F51", "7. Evaluation Metrics", "Accuracy, Precision, Recall,\nF1-score, RMSE, ROC-AUC"),
        (0.5, 1.4, 2.8, 1.5, "#6D597A", "8. Output Artifacts", "CSV Metrics, Rules TXT,\nTree & Confusion Matrix PNGs"),
    ]

    def draw_box(x: float, y: float, w: float, h: float, color: str, title: str, body: str) -> None:
        text_color = "#1A1A1A" if color in {"#E9C46A", "#F4A261"} else "white"
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=color,
            edgecolor="#222222",
            linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=text_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.4, color=text_color, linespacing=1.35)

    def draw_arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=8,head_width=5",
            color="#264653",
            linewidth=2.0,
        )
        ax.add_patch(arr)

    for box in row1 + row2:
        draw_box(*box)

    # Row 1 arrows (L -> R)
    for x_start in (3.38, 6.78, 10.18):
        draw_arrow(x_start, 5.15, x_start + 0.44, 5.15)
    # Turn arrow (4 -> 5)
    draw_arrow(12.1, 4.30, 12.1, 3.00)
    # Row 2 arrows (R -> L)
    for x_start in (10.62, 7.22, 3.82):
        draw_arrow(x_start, 2.15, x_start - 0.44, 2.15)

    ax.text(
        7.0,
        6.55,
        "EEG Emotion & Arousal Classification Workflow (Decision Tree)",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#1D3557",
    )
    ax.text(
        7.0,
        0.55,
        "Leak-Free Design: Affect ratings (valence/arousal/dominance) are excluded from EEG features; imputers, clippers, and scalers fit on train only.",
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
        color="#444444",
    )

    fig.tight_layout()
    fig.savefig(output_dir / "eeg_classification_flowchart.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrices(
    panels: list[tuple[str, np.ndarray, list[str]]],
    output_dir: Path,
) -> None:
    """Plot side-by-side confusion matrices (multi-class & binary)."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6))
    if n == 1:
        axes = [axes]

    for ax, (title, cm, labels) in zip(axes, panels):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            linewidths=0.6,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")

    fig.suptitle("Decision Tree Confusion Matrix Comparison (Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_decision_tree_diagram(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    output_dir: Path,
    max_display_depth: int = 4,
) -> None:
    """Render a clean, readable Decision Tree diagram."""
    fig, ax = plt.subplots(figsize=(20, 10))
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
        f"leaves={clf.get_n_leaves()}, shown up to depth {max_display_depth})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "decision_tree.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_depth_curve(depth_df: pd.DataFrame, output_dir: Path) -> None:
    """Visualize bias-variance tradeoff (F1 and RMSE vs max_depth)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(depth_df))
    labels = depth_df["max_depth"].tolist()

    axes[0].plot(x, depth_df["train_f1"], marker="o", color="#E76F51", linewidth=2, label="Train Macro F1")
    axes[0].plot(x, depth_df["cv_f1_mean"], marker="s", color="#457B9D", linewidth=2, label="CV Macro F1")
    axes[0].plot(x, depth_df["test_f1"], marker="^", color="#2A9D8F", linewidth=2, label="Test Macro F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25)
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Macro F1-score")
    axes[0].set_title("Bias-Variance Tradeoff vs max_depth")
    axes[0].set_ylim(0.35, 1.05)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(x, depth_df["test_rmse"], marker="o", color="#8D5A97", linewidth=2, label="Test Label RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25)
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("RMSE (lower is better)")
    axes[1].set_title("Test RMSE vs max_depth")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Decision Tree Complexity & Generalization", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "depth_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, output_dir: Path, top_k: int = 12) -> None:
    """Plot top EEG features by Decision Tree split importance and MI score."""
    top = imp_df.head(top_k).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    axes[0].barh(top["feature"], top["tree_importance"], color="#457B9D")
    axes[0].set_title(f"Top-{top_k} Decision Tree Split Importance")
    axes[0].set_xlabel("Normalized Impurity Decrease")

    top_mi = imp_df.sort_values("mutual_info", ascending=False).head(top_k).iloc[::-1]
    axes[1].barh(top_mi["feature"], top_mi["mutual_info"], color="#2A9D8F")
    axes[1].set_title(f"Top-{top_k} Mutual Information (Train Only)")
    axes[1].set_xlabel("Mutual Information Score")

    fig.suptitle("EEG Feature Importance for Decision Tree Classification", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
