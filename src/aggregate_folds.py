"""Aggregate multi-fold (or single-split) baseline results and generate rich visual charts.

Automatically produces 7 presentation-ready figures inside <exp_dir>/figures/:
  01_confusion_matrix.png              (Normalized % + raw count in each cell, paper style)
  02_per_class_prf1_bars.png           (Grouped Precision / Recall / F1 bars per emotion)
  03_fold_accuracy_vs_paper.png        (Per-fold Accuracy & Macro-F1 bars + Mean + Paper line)
  04_learning_curves_mean_std.png      (Train/Test Accuracy & Loss curves with +/-1 std band)
  05_paper_vs_reproduction_bars.png    (Headline scorecard: Paper Acc vs Our Acc, P, R, F1)
  06_confidence_distribution.png       (Softmax confidence histogram: Correct vs Misclassified)
  07_sample_and_hard_cases_gallery.png (Real 224x224 MTCNN face crops per class + errors/low-conf)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

PAPER_BENCHMARKS = {
    "KMU-FED": {
        "protocol": "10-fold cross-validation (90 epochs, bs=128, lr=0.001)",
        "reported_accuracy_pct": 97.273,
    },
    "KDEF": {
        "protocol": "Single 80:20 split / Fold 1 of 5 (400 epochs, bs=32, lr=0.0001)",
        "reported_accuracy_pct": 92.441,
    },
}


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "figure.dpi": 160,
            "savefig.dpi": 240,
        }
    )


def plot_01_confusion_matrix(
    cm: np.ndarray, class_names: list[str], out_path: Path, title: str
) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0
    )

    fig, ax = plt.subplots(figsize=(8.0, 6.6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall", rotation=270, labelpad=15)

    labels = [c.capitalize() for c in class_names]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val * 100:.1f}%\n({cnt})",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if val > 0.5 else "black",
            )

    ax.set_title(title, pad=12)
    ax.set_ylabel("True Emotion")
    ax.set_xlabel("Predicted Emotion")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_02_per_class_bars(
    pooled_per_class: dict, class_names: list[str], dataset_name: str, macro_f1: float, out_path: Path
) -> None:
    if not pooled_per_class:
        return
    x = np.arange(len(class_names))
    width = 0.25

    prec = [pooled_per_class[c]["precision"] * 100.0 for c in class_names]
    rec = [pooled_per_class[c]["recall"] * 100.0 for c in class_names]
    f1 = [pooled_per_class[c]["f1-score"] * 100.0 for c in class_names]
    xlabels = [
        f"{c.capitalize()}\n(n={int(pooled_per_class[c]['support'])})" for c in class_names
    ]

    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    b1 = ax.bar(x - width, prec, width, label="Precision", color="#1f77b4")
    b2 = ax.bar(x, rec, width, label="Recall", color="#2ca02c")
    b3 = ax.bar(x + width, f1, width, label="F1-Score", color="#ff7f0e")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(f"{dataset_name} — Per-Class Precision, Recall & F1 (Pooled Macro-F1: {macro_f1 * 100:.2f}%)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_03_fold_accuracy_vs_paper(
    fold_metrics: list[dict],
    dataset_name: str,
    mean_acc_pct: float,
    std_acc_pct: float,
    paper_acc_pct: float | None,
    out_path: Path,
) -> None:
    folds = [f"Fold {m['fold']}" for m in fold_metrics]
    accs = [float(m["best_test_accuracy"]) * 100.0 for m in fold_metrics]
    f1s = [float(m["macro_f1"]) * 100.0 for m in fold_metrics]

    x = np.arange(len(folds))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(7.5, len(folds) * 0.95 + 2.0), 5.0))
    b1 = ax.bar(x - width / 2, accs, width, label="Fold Accuracy (%)", color="#2b5c8f")
    b2 = ax.bar(x + width / 2, f1s, width, label="Fold Macro-F1 (%)", color="#59a14f")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.axhline(
        mean_acc_pct,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.8,
        label=f"Our Mean Acc: {mean_acc_pct:.2f}% (±{std_acc_pct:.2f}%)",
    )
    if paper_acc_pct is not None:
        ax.axhline(
            paper_acc_pct,
            color="#d62728",
            linestyle=":",
            linewidth=2.2,
            label=f"Paper Reported: {paper_acc_pct:.2f}%",
        )

    ax.set_title(f"{dataset_name} — Per-Fold Performance vs. Paper Benchmark")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_04_learning_curves(fold_metrics: list[dict], dataset_name: str, out_path: Path) -> None:
    histories = [m.get("history", []) for m in fold_metrics if m.get("history")]
    if not histories:
        return
    min_len = min(len(h) for h in histories)
    if min_len == 0:
        return

    epochs = np.array([histories[0][i]["epoch"] for i in range(min_len)])
    train_acc = np.array([[h[i]["train_acc"] * 100.0 for i in range(min_len)] for h in histories])
    test_acc = np.array([[h[i]["test_acc"] * 100.0 for i in range(min_len)] for h in histories])
    train_loss = np.array([[h[i]["train_loss"] for i in range(min_len)] for h in histories])
    test_loss = np.array([[h[i]["test_loss"] for i in range(min_len)] for h in histories])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for arr, label, color in [
        (train_acc, "Train Accuracy", "#1f77b4"),
        (test_acc, "Test Accuracy", "#d62728"),
    ]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax1.plot(epochs, mean, linewidth=2.0, label=label, color=color)
        if arr.shape[0] > 1:
            ax1.fill_between(epochs, mean - std, np.minimum(100.0, mean + std), color=color, alpha=0.18)

    ax1.set_title("Accuracy Convergence Across Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right")

    for arr, label, color in [
        (train_loss, "Train Loss", "#1f77b4"),
        (test_loss, "Test Loss", "#d62728"),
    ]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax2.plot(epochs, mean, linewidth=2.0, label=label, color=color)
        if arr.shape[0] > 1:
            ax2.fill_between(epochs, np.maximum(0.0, mean - std), mean + std, color=color, alpha=0.18)

    ax2.set_title("Cross-Entropy Loss Across Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right")

    fold_note = f"Mean ± 1 SD across {len(histories)} folds" if len(histories) > 1 else f"Fold {fold_metrics[0]['fold']}"
    fig.suptitle(f"{dataset_name} ShuffViT-DFER Learning Curves ({fold_note})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_05_scorecard_vs_paper(summary: dict, out_path: Path) -> None:
    labels = []
    values = []
    colors = []

    paper_acc = summary["paper_reference"].get("reported_accuracy_pct")
    if paper_acc is not None:
        labels.append("Paper\nAccuracy")
        values.append(float(paper_acc))
        colors.append("#7f7f7f")

    labels.extend(
        [
            "Our Mean\nFold Acc",
            "Our Pooled\nAccuracy",
            "Pooled Macro\nPrecision",
            "Pooled Macro\nRecall",
            "Pooled Macro\nF1-Score",
        ]
    )
    values.extend(
        [
            float(summary["mean_accuracy_pct"]),
            float(summary["pooled_accuracy_pct"]),
            float(summary["pooled_macro_precision"]) * 100.0,
            float(summary["pooled_macro_recall"]) * 100.0,
            float(summary["pooled_macro_f1"]) * 100.0,
        ]
    )
    colors.extend(["#1f77b4", "#2b5c8f", "#2ca02c", "#59a14f", "#ff7f0e"])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bars = ax.bar(x, values, width=0.55, color=colors)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    ax.set_title(f"{summary['dataset']} — Baseline Reproduction Scorecard vs. Paper")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_06_confidence_distribution(
    pred_rows: list[dict], dataset_name: str, out_path: Path
) -> None:
    if not pred_rows:
        return
    correct_conf = [float(r["confidence"]) * 100.0 for r in pred_rows if int(r["correct"]) == 1]
    wrong_conf = [float(r["confidence"]) * 100.0 for r in pred_rows if int(r["correct"]) == 0]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bins = np.linspace(0, 100, 21)
    if correct_conf:
        ax.hist(
            correct_conf,
            bins=bins,
            alpha=0.75,
            color="#2ca02c",
            label=f"Correct Predictions (n={len(correct_conf)}, mean={np.mean(correct_conf):.1f}%)",
        )
    if wrong_conf:
        ax.hist(
            wrong_conf,
            bins=bins,
            alpha=0.80,
            color="#d62728",
            label=f"Misclassified (n={len(wrong_conf)}, mean={np.mean(wrong_conf):.1f}%)",
        )

    ax.set_title(f"{dataset_name} — Model Prediction Confidence Distribution")
    ax.set_xlabel("Predicted Softmax Confidence (%)")
    ax.set_ylabel("Number of Test Images")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_07_sample_and_hard_cases_gallery(
    h5_path: Path | None,
    pred_rows: list[dict],
    class_names: list[str],
    dataset_name: str,
    out_path: Path,
) -> None:
    if h5_path is None or not h5_path.is_file():
        return

    with h5py.File(h5_path, "r") as hf:
        pixels = hf["data_pixel"][:]
        labels = hf["data_label"][:]
        filenames = [
            f.decode("utf-8") if isinstance(f, bytes) else str(f)
            for f in hf["filenames"][:]
        ]

    fname_to_idx = {fn: idx for idx, fn in enumerate(filenames)}
    ncols = len(class_names)
    fig, axes = plt.subplots(2, ncols, figsize=(2.2 * ncols, 5.2))

    # Row 0: One representative MTCNN face crop per emotion class
    for cls_idx, cls_name in enumerate(class_names):
        ax = axes[0, cls_idx]
        matches = np.where(labels == cls_idx)[0]
        if len(matches) > 0:
            ax.imshow(pixels[int(matches[0])])
        ax.set_title(f"Class: {cls_name.capitalize()}", fontsize=10, color="#1f77b4")
        ax.axis("off")

    # Row 1: Misclassified samples first, then lowest-confidence correct samples
    sorted_hard = sorted(
        [r for r in pred_rows if r["filename"] in fname_to_idx],
        key=lambda r: (int(r["correct"]), float(r["confidence"])),
    )

    for col in range(ncols):
        ax = axes[1, col]
        if col < len(sorted_hard):
            row = sorted_hard[col]
            img = pixels[fname_to_idx[row["filename"]]]
            is_ok = int(row["correct"]) == 1
            conf = float(row["confidence"]) * 100.0
            ax.imshow(img)
            tag = "OK (low conf)" if is_ok else "ERROR"
            color = "#2ca02c" if is_ok else "#d62728"
            ax.set_title(
                f"{tag}\nT:{row['true_label'][:6]} → P:{row['pred_label'][:6]} ({conf:.0f}%)",
                fontsize=8.8,
                color=color,
            )
        ax.axis("off")

    fig.suptitle(
        f"{dataset_name} — Top: MTCNN 224×224 Samples per Class | Bottom: Misclassified / Hardest Test Cases",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def aggregate_experiment_dir(exp_dir: Path, h5_path: Path | None = None) -> dict:
    _configure_plot_style()
    metric_files = sorted(
        exp_dir.glob("fold*_clean_metrics.json"),
        key=lambda p: int(re.search(r"fold(\d+)_", p.name).group(1)),
    )
    if not metric_files:
        raise FileNotFoundError(f"No fold*_clean_metrics.json files found in {exp_dir}")

    fold_metrics = [json.loads(p.read_text()) for p in metric_files]
    dataset_name = fold_metrics[0]["dataset"]
    num_folds = fold_metrics[0].get("num_folds", len(fold_metrics))
    class_names: list[str] = fold_metrics[0]["class_names"]
    name_to_idx = {c: i for i, c in enumerate(class_names)}

    if h5_path is None:
        default_h5 = (
            Path("data/kdef/kdef_mtcnn_224.h5")
            if dataset_name.upper().startswith("KDEF")
            else Path("data/kmu-fed/kmu_mtcnn_224.h5")
        )
        if default_h5.is_file():
            h5_path = default_h5

    completed_folds = [int(m["fold"]) for m in fold_metrics]
    accs = np.array([float(m["best_test_accuracy"]) for m in fold_metrics])
    macro_ps = np.array([float(m["macro_precision"]) for m in fold_metrics])
    macro_rs = np.array([float(m["macro_recall"]) for m in fold_metrics])
    macro_f1s = np.array([float(m["macro_f1"]) for m in fold_metrics])
    weighted_f1s = np.array([float(m["weighted_f1"]) for m in fold_metrics])

    pooled_true: list[int] = []
    pooled_pred: list[int] = []
    pred_rows: list[dict] = []
    for m in fold_metrics:
        k = m["fold"]
        pred_csv = exp_dir / f"fold{k}_clean_predictions.csv"
        if pred_csv.is_file():
            with pred_csv.open("r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    pred_rows.append(row)
                    pooled_true.append(name_to_idx[row["true_label"]])
                    pooled_pred.append(name_to_idx[row["pred_label"]])

    if pooled_true:
        pooled_acc = float(accuracy_score(pooled_true, pooled_pred))
        p_mp, p_mr, p_mf1, _ = precision_recall_fscore_support(
            pooled_true, pooled_pred, average="macro", zero_division=0
        )
        p_wp, p_wr, p_wf1, _ = precision_recall_fscore_support(
            pooled_true, pooled_pred, average="weighted", zero_division=0
        )
        pooled_cm = confusion_matrix(
            pooled_true, pooled_pred, labels=list(range(len(class_names)))
        )
        pooled_report = classification_report(
            pooled_true,
            pooled_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        pooled_per_class = {c: pooled_report[c] for c in class_names}
    else:
        pooled_cm = np.sum([np.asarray(m["confusion_matrix"]) for m in fold_metrics], axis=0)
        pooled_acc = float(np.trace(pooled_cm) / max(1, pooled_cm.sum()))
        p_mp = float(macro_ps.mean())
        p_mr = float(macro_rs.mean())
        p_mf1 = float(macro_f1s.mean())
        p_wp = float(np.mean([m["weighted_precision"] for m in fold_metrics]))
        p_wr = float(np.mean([m["weighted_recall"] for m in fold_metrics]))
        p_wf1 = float(weighted_f1s.mean())
        pooled_per_class = {c: fold_metrics[0]["per_class"][c] for c in class_names}

    per_class_fold_stats = {}
    for cls in class_names:
        cls_f1 = np.array([float(m["per_class"][cls]["f1-score"]) for m in fold_metrics])
        cls_p = np.array([float(m["per_class"][cls]["precision"]) for m in fold_metrics])
        cls_r = np.array([float(m["per_class"][cls]["recall"]) for m in fold_metrics])
        per_class_fold_stats[cls] = {
            "mean_precision": round(float(cls_p.mean()), 4),
            "std_precision": round(float(cls_p.std(ddof=0)), 4),
            "mean_recall": round(float(cls_r.mean()), 4),
            "std_recall": round(float(cls_r.std(ddof=0)), 4),
            "mean_f1": round(float(cls_f1.mean()), 4),
            "std_f1": round(float(cls_f1.std(ddof=0)), 4),
        }

    paper_info = PAPER_BENCHMARKS.get(dataset_name, {})
    paper_acc_pct = paper_info.get("reported_accuracy_pct")
    mean_acc_pct = round(float(accs.mean() * 100.0), 3)
    std_acc_pct = round(float(accs.std(ddof=0) * 100.0), 3)
    pooled_acc_pct = round(float(pooled_acc * 100.0), 3)

    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset": dataset_name,
        "num_folds_configured": num_folds,
        "completed_folds": completed_folds,
        "num_completed_folds": len(completed_folds),
        "is_complete_cv": len(completed_folds) == num_folds,
        "mean_accuracy": round(float(accs.mean()), 4),
        "std_accuracy": round(float(accs.std(ddof=0)), 4),
        "min_accuracy": round(float(accs.min()), 4),
        "max_accuracy": round(float(accs.max()), 4),
        "mean_accuracy_pct": mean_acc_pct,
        "std_accuracy_pct": std_acc_pct,
        "mean_macro_precision": round(float(macro_ps.mean()), 4),
        "mean_macro_recall": round(float(macro_rs.mean()), 4),
        "mean_macro_f1": round(float(macro_f1s.mean()), 4),
        "std_macro_f1": round(float(macro_f1s.std(ddof=0)), 4),
        "mean_weighted_f1": round(float(weighted_f1s.mean()), 4),
        "pooled_total_test_samples": int(pooled_cm.sum()),
        "pooled_accuracy": round(pooled_acc, 4),
        "pooled_accuracy_pct": pooled_acc_pct,
        "pooled_macro_precision": round(float(p_mp), 4),
        "pooled_macro_recall": round(float(p_mr), 4),
        "pooled_macro_f1": round(float(p_mf1), 4),
        "pooled_weighted_precision": round(float(p_wp), 4),
        "pooled_weighted_recall": round(float(p_wr), 4),
        "pooled_weighted_f1": round(float(p_wf1), 4),
        "paper_reference": {
            **paper_info,
            "delta_mean_acc_pct_vs_paper": (
                round(mean_acc_pct - paper_acc_pct, 3) if paper_acc_pct is not None else None
            ),
            "delta_pooled_acc_pct_vs_paper": (
                round(pooled_acc_pct - paper_acc_pct, 3) if paper_acc_pct is not None else None
            ),
        },
        "figures_dir": str(fig_dir),
        "class_names": class_names,
        "per_class_across_folds": per_class_fold_stats,
        "pooled_per_class": pooled_per_class,
        "pooled_confusion_matrix": pooled_cm.tolist(),
        "per_fold_overview": [
            {
                "fold": m["fold"],
                "best_epoch": m["best_epoch"],
                "epochs": m["epochs"],
                "test_samples": m["test_samples"],
                "best_test_accuracy": m["best_test_accuracy"],
                "macro_f1": m["macro_f1"],
                "train_seconds": m["total_train_seconds"],
            }
            for m in fold_metrics
        ],
    }

    (exp_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2))

    table_csv = exp_dir / "per_fold_table.csv"
    with table_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "fold",
                "epochs",
                "best_epoch",
                "test_samples",
                "accuracy_pct",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "train_seconds",
            ]
        )
        for m in fold_metrics:
            writer.writerow(
                [
                    m["fold"],
                    m["epochs"],
                    m["best_epoch"],
                    m["test_samples"],
                    f"{m['best_test_accuracy'] * 100:.2f}",
                    f"{m['macro_precision']:.4f}",
                    f"{m['macro_recall']:.4f}",
                    f"{m['macro_f1']:.4f}",
                    f"{m['weighted_f1']:.4f}",
                    f"{m['total_train_seconds']:.1f}",
                ]
            )

    # Generate all 7 presentation figures automatically!
    fold_tag = f"{len(completed_folds)}/{num_folds} folds" if len(completed_folds) > 1 else f"Fold {completed_folds[0]}/{num_folds}"
    plot_01_confusion_matrix(
        pooled_cm,
        class_names,
        fig_dir / "01_confusion_matrix.png",
        title=f"{dataset_name} ShuffViT-DFER ({fold_tag}) — Acc: {pooled_acc_pct:.2f}%",
    )
    plot_02_per_class_bars(
        pooled_per_class,
        class_names,
        dataset_name,
        p_mf1,
        fig_dir / "02_per_class_prf1_bars.png",
    )
    plot_03_fold_accuracy_vs_paper(
        fold_metrics,
        dataset_name,
        mean_acc_pct,
        std_acc_pct,
        paper_acc_pct,
        fig_dir / "03_fold_accuracy_vs_paper.png",
    )
    plot_04_learning_curves(
        fold_metrics,
        dataset_name,
        fig_dir / "04_learning_curves_mean_std.png",
    )
    plot_05_scorecard_vs_paper(
        summary,
        fig_dir / "05_paper_vs_reproduction_bars.png",
    )
    plot_06_confidence_distribution(
        pred_rows,
        dataset_name,
        fig_dir / "06_confidence_distribution.png",
    )
    plot_07_sample_and_hard_cases_gallery(
        h5_path,
        pred_rows,
        class_names,
        dataset_name,
        fig_dir / "07_sample_and_hard_cases_gallery.png",
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-fold baseline results & generate 7 visual charts")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        required=True,
        help="Experiment output folder containing fold*_clean_metrics.json (e.g., outputs/kmu_10fold)",
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=None,
        help="Optional path to .h5 dataset for generating the face sample & error gallery",
    )
    args = parser.parse_args()

    summary = aggregate_experiment_dir(args.exp_dir, h5_path=args.h5_path)
    print(
        f"\nAggregated {summary['dataset']} ({summary['num_completed_folds']}/"
        f"{summary['num_folds_configured']} folds):"
    )
    print(
        f"  Mean Fold Acc:   {summary['mean_accuracy_pct']:.3f}% +/- {summary['std_accuracy_pct']:.3f}%"
    )
    print(f"  Pooled OOF Acc:  {summary['pooled_accuracy_pct']:.3f}% (N={summary['pooled_total_test_samples']})")
    print(f"  Mean Macro-F1:   {summary['mean_macro_f1']:.4f}")
    if summary["paper_reference"].get("reported_accuracy_pct") is not None:
        p_acc = summary["paper_reference"]["reported_accuracy_pct"]
        delta = summary["paper_reference"]["delta_pooled_acc_pct_vs_paper"]
        print(f"  Paper Reported:  {p_acc:.3f}% (Delta: {delta:+.3f}%)")
    print(f"  Saved summary:   {args.exp_dir / 'summary_metrics.json'}")
    print(f"  Saved 7 figures: {args.exp_dir / 'figures'}")


if __name__ == "__main__":
    main()
