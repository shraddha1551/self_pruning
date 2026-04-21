"""
plots.py
--------
All matplotlib visualisations for the case study report.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def plot_gate_distribution(all_gates: np.ndarray, lambda_val: float, save: bool = True):
    """
    Histogram of gate values for a trained model.
    A successful result shows a spike near 0 (pruned) and a cluster near 1 (active).
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(all_gates, bins=100, color="#4C72B0", edgecolor="white", linewidth=0.3)
    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.5,
               label="Prune threshold (0.01)")

    pruned_pct = 100 * (all_gates < 0.01).mean()
    ax.set_title(
        f"Gate Value Distribution  |  λ = {lambda_val}\n"
        f"{pruned_pct:.1f}% of gates below prune threshold",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    if save:
        path = RESULTS_DIR / f"gate_distribution_lambda_{lambda_val}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


def plot_sparsity_accuracy_tradeoff(
    lambda_vals: list,
    accuracies: list,
    sparsities: list,
):
    """
    Dual-axis plot: sparsity and accuracy vs lambda.
    Makes the trade-off visually obvious for the report.
    """
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    color_acc = "#2ca02c"
    color_sparse = "#d62728"

    ax1.plot(lambda_vals, accuracies, "o-", color=color_acc,
             linewidth=2, markersize=7, label="Test Accuracy (%)")
    ax2.plot(lambda_vals, sparsities, "s--", color=color_sparse,
             linewidth=2, markersize=7, label="Sparsity (%)")

    ax1.set_xlabel("λ (Sparsity Regularisation Strength)", fontsize=12)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=12, color=color_acc)
    ax2.set_ylabel("Sparsity Level (%)", fontsize=12, color=color_sparse)
    ax1.tick_params(axis="y", labelcolor=color_acc)
    ax2.tick_params(axis="y", labelcolor=color_sparse)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=10)

    ax1.set_title("Sparsity vs Accuracy Trade-off Across λ Values",
                  fontsize=13, fontweight="bold")
    ax1.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    plt.tight_layout()

    path = RESULTS_DIR / "sparsity_accuracy_tradeoff.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


def plot_training_curves(history: dict, lambda_val: float):
    """
    4-panel training dashboard:
    - Total loss, Classification loss, Sparsity loss, Test accuracy
    """
    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    epochs = range(1, len(history["total_loss"]) + 1)

    panels = [
        (gs[0, 0], history["total_loss"],   "Total Loss",           "#4C72B0"),
        (gs[0, 1], history["cls_loss"],      "Classification Loss",  "#55A868"),
        (gs[1, 0], history["sparse_loss"],   "Sparsity Loss (L1)",   "#C44E52"),
        (gs[1, 1], history["test_acc"],      "Test Accuracy (%)",    "#8172B2"),
    ]

    for spec, values, title, color in panels:
        ax = fig.add_subplot(spec)
        ax.plot(epochs, values, color=color, linewidth=2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Training Dashboard  |  λ = {lambda_val}",
                 fontsize=14, fontweight="bold", y=1.01)

    path = RESULTS_DIR / f"training_curves_lambda_{lambda_val}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


def plot_confusion_matrix(matrix: np.ndarray, class_names: list, lambda_val: float):
    """Heatmap confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = matrix.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if matrix[i, j] > thresh else "black")

    ax.set_title(f"Confusion Matrix  |  λ = {lambda_val}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    plt.tight_layout()

    path = RESULTS_DIR / f"confusion_matrix_lambda_{lambda_val}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)
