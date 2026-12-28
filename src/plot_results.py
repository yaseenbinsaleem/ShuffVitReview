"""Generate research-paper style plots from ShuffViT-DFER evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_training_curves(metrics: dict, out_path: Path) -> None:
    """Plot Train vs. Test accuracy and loss curves across epochs."""
    history = metrics.get("history", [])
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    train_acc = [row["train_acc"] * 100.0 for row in history]
    test_acc = [row["test_acc"] * 100.0 for row in history]
    train_loss = [row["train_loss"] for row in history]
    test_loss = [row["test_loss"] for row in history]
    best_epoch = metrics.get("best_epoch")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, train_acc, marker="o", linewidth=2, label="Train Accuracy", color="#1f77b4")
    ax1.plot(epochs, test_acc, marker="s", linewidth=2, label="Test Accuracy", color="#d62728")
    if best_epoch in epochs:
        idx = epochs.index(best_epoch)
        ax1.scatter([best_epoch], [test_acc[idx]], s=90, zorder=5, color="#2ca02c", label=f"Best ({test_acc[idx]:.2f}%)")
    ax1.set_title("Accuracy vs. Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(epochs)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True)

    ax2.plot(epochs, train_loss, marker="o", linewidth=2, label="Train Loss", color="#1f77b4")
    ax2.plot(epochs, test_loss, marker="s", linewidth=2, label="Test Loss", color="#d62728")
    ax2.set_title("Loss vs. Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True)

    dataset = metrics.get("dataset", "KMU-FED")
    fold = metrics.get("fold", "?")
    fig.suptitle(f"ShuffViT-DFER Training & Validation Curves ({dataset}, Fold {fold})", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(metrics: dict, out_path: Path) -> None:
    """Plot normalized confusion matrix with raw sample counts."""
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    class_names = [name.capitalize() for name in metrics["class_names"]]
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Proportion", rotation=270, labelpad=16)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(class_names)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_norm[i, j]
            count = int(cm[i, j])
            color = "white" if val > thresh else "black"
            ax.text(j, i, f"{val:.2f}\n({count})", ha="center", va="center", color=color, fontsize=9.5)

    acc_pct = metrics.get("best_test_accuracy", 0.0) * 100.0
    dataset = metrics.get("dataset", "KMU-FED")
    fold = metrics.get("fold", "?")
    ax.set_title(f"Confusion Matrix — {dataset} Fold {fold} (Acc: {acc_pct:.2f}%)", pad=12)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_metrics(metrics: dict, out_path: Path) -> None:
    """Plot per-class Precision, Recall, and F1-Score alongside support counts."""
    per_class = metrics["per_class"]
    class_names = metrics["class_names"]
    labels = [f"{name.capitalize()}\n(n={int(per_class[name]['support'])})" for name in class_names]

    precision = [per_class[name]["precision"] * 100.0 for name in class_names]
    recall = [per_class[name]["recall"] * 100.0 for name in class_names]
    f1 = [per_class[name]["f1-score"] * 100.0 for name in class_names]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    rects1 = ax.bar(x - width, precision, width, label="Precision", color="#1f77b4")
    rects2 = ax.bar(x, recall, width, label="Recall", color="#2ca02c")
    rects3 = ax.bar(x + width, f1, width, label="F1-Score", color="#ff7f0e")

    for rects in (rects1, rects2, rects3):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.0f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    dataset = metrics.get("dataset", "KMU-FED")
    fold = metrics.get("fold", "?")
    macro_f1 = metrics.get("macro_f1", 0.0) * 100.0
    ax.set_title(f"Per-Class Performance — {dataset} Fold {fold} (Macro F1: {macro_f1:.2f}%)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate research-paper style plots from metrics JSON.")
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("outputs/kmu_fold1_clean_metrics.json"),
        help="Path to metrics JSON file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory to save generated PNG figures.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="kmu_fold1",
        help="Filename prefix for saved plots.",
    )
    args = parser.parse_args()

    _configure_style()
    with args.metrics.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves_path = args.out_dir / f"{args.prefix}_training_curves.png"
    cm_path = args.out_dir / f"{args.prefix}_confusion_matrix.png"
    per_class_path = args.out_dir / f"{args.prefix}_per_class_metrics.png"

    plot_training_curves(metrics, curves_path)
    plot_confusion_matrix(metrics, cm_path)
    plot_per_class_metrics(metrics, per_class_path)

    print(f"Saved: {curves_path}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {per_class_path}")


if __name__ == "__main__":
    main()
