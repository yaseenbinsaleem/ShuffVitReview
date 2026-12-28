"""Extension 4: Evaluate ShuffViT-DFER robustness to image quality degradations.

Loads saved fold checkpoint(s) (no retraining), evaluates Clean + 3 distortion types
(Gaussian blur, reduced brightness, Gaussian noise) across 4 severity levels each,
logs Accuracy / Precision / Recall / F1 / per-class metrics + deltas vs. Clean,
and generates 4 presentation-ready charts inside <out_dir>/figures/.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = REPO_ROOT / "baseline"
SRC_DIR = REPO_ROOT / "src"
for p in (str(BASELINE_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from degradations import DEGRADATION_SPECS, apply_degradation  # noqa: E402
from models.combmodel1 import CombinedModel  # noqa: E402
from run_baseline_folds import build_fold_indices, get_device  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@contextmanager
def allow_legacy_torch_load():
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_load


class DegradedTestDataset(Dataset):
    def __init__(
        self,
        pixels: np.ndarray,
        labels: np.ndarray,
        indices: list[int],
        kind: str,
        level: float,
        seed: int = 42,
    ) -> None:
        self.pixels = pixels[indices]
        self.labels = labels[indices]
        self.indices = indices
        self.kind = kind
        self.level = level
        self.seed = seed
        self.tf = T.Compose(
            [
                T.ToPILImage(),
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        raw_img = self.pixels[idx]
        # Deterministic per-sample RNG so Gaussian noise is 100% reproducible
        rng = np.random.default_rng(self.seed + int(self.indices[idx]))
        degraded = apply_degradation(raw_img, self.kind, self.level, rng=rng)
        return self.tf(degraded), int(self.labels[idx])


def discover_checkpoints(ckpt_dir: Path, pattern: str) -> list[Path]:
    paths = sorted(
        ckpt_dir.glob(pattern),
        key=lambda p: (
            int(m.group(1)) if (m := re.search(r"fold(\d+)_", p.name)) else 0,
            p.name,
        ),
    )
    if not paths:
        raise FileNotFoundError(f"No checkpoints matching '{pattern}' found in {ckpt_dir}")
    return paths


@torch.no_grad()
def predict_condition(
    ckpt_paths: list[Path],
    pixels: np.ndarray,
    labels: np.ndarray,
    num_folds: int,
    reverse_fold1: bool,
    class_names: list[str],
    kind: str,
    level: float,
    bs: int,
    seed: int,
    device: torch.device,
) -> dict:
    pooled_true: list[int] = []
    pooled_pred: list[int] = []

    for ckpt_path in ckpt_paths:
        with allow_legacy_torch_load():
            ckpt = torch.load(ckpt_path, map_location=device)

        fold = int(ckpt.get("fold", 1))
        ckpt_num_folds = int(ckpt.get("num_folds", num_folds))
        ckpt_rev = bool(ckpt.get("reverse_fold1", reverse_fold1))

        _, test_idx = build_fold_indices(
            labels, fold=fold, num_folds=ckpt_num_folds, reverse_fold1=ckpt_rev
        )
        ds = DegradedTestDataset(pixels, labels, test_idx, kind=kind, level=level, seed=seed)
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

        model = CombinedModel(num_classes=len(class_names)).to(device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["net"]
        model.load_state_dict(state_dict)
        model.eval()

        for x, y in loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().tolist()
            pooled_pred.extend(preds)
            pooled_true.extend(y.tolist())

    acc = float(accuracy_score(pooled_true, pooled_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        pooled_true, pooled_pred, average="macro", zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        pooled_true, pooled_pred, average="weighted", zero_division=0
    )
    report = classification_report(
        pooled_true,
        pooled_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "n_samples": len(pooled_true),
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "weighted_precision": round(float(wp), 4),
        "weighted_recall": round(float(wr), 4),
        "weighted_f1": round(float(wf1), 4),
        "per_class": {c: report[c] for c in class_names},
    }


def _configure_style() -> None:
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


def plot_ext4_01_severity_curves(
    clean_res: dict,
    sweep_rows: list[dict],
    selected_specs: dict,
    dataset_name: str,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))
    colors = {
        "gaussian_blur": "#1f77b4",
        "reduced_brightness": "#ff7f0e",
        "gaussian_noise": "#d62728",
    }
    markers = {
        "gaussian_blur": "o",
        "reduced_brightness": "s",
        "gaussian_noise": "^",
    }
    sev_x = [0, 1, 2, 3, 4]
    sev_labels = ["Clean\n(0)", "Mild\n(1)", "Moderate\n(2)", "Strong\n(3)", "Severe\n(4)"]

    for kind, spec in selected_specs.items():
        rows = sorted(
            [r for r in sweep_rows if r["degradation"] == kind],
            key=lambda r: r["severity_idx"],
        )
        accs = [clean_res["accuracy_pct"]] + [r["accuracy_pct"] for r in rows]
        f1s = [clean_res["macro_f1"] * 100.0] + [r["macro_f1"] * 100.0 for r in rows]

        ax1.plot(sev_x, accs, marker=markers[kind], linewidth=2.2, label=spec.display_name, color=colors[kind])
        ax2.plot(sev_x, f1s, marker=markers[kind], linewidth=2.2, label=spec.display_name, color=colors[kind])

    for ax, title, ylabel in [
        (ax1, "Accuracy vs. Degradation Severity", "Accuracy (%)"),
        (ax2, "Macro-F1 Score vs. Degradation Severity", "Macro-F1 (%)"),
    ]:
        ax.set_title(title)
        ax.set_xticks(sev_x)
        ax.set_xticklabels(sev_labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 108)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", frameon=True)

    fig.suptitle(f"{dataset_name} — Extension 4: Robustness Across Distortion Severities", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ext4_02_clean_vs_degraded_bars(
    clean_res: dict,
    sweep_rows: list[dict],
    selected_specs: dict,
    dataset_name: str,
    out_path: Path,
) -> None:
    categories = ["Clean"]
    accs = [clean_res["accuracy_pct"]]
    f1s = [clean_res["macro_f1"] * 100.0]
    precs = [clean_res["macro_precision"] * 100.0]
    recs = [clean_res["macro_recall"] * 100.0]

    for kind, spec in selected_specs.items():
        rows = sorted(
            [r for r in sweep_rows if r["degradation"] == kind],
            key=lambda r: r["severity_idx"],
        )
        # If running 1 degradation, show all 4 severities; if multiple, show Mod & Sev
        chosen = rows if len(selected_specs) == 1 else [r for r in rows if r["severity_idx"] in (2, 4)]
        for match in chosen:
            categories.append(f"{spec.display_name.split()[1]}\n({match['severity_label'].split('(')[-1].rstrip(')')})")
            accs.append(match["accuracy_pct"])
            f1s.append(match["macro_f1"] * 100.0)
            precs.append(match["macro_precision"] * 100.0)
            recs.append(match["macro_recall"] * 100.0)

    x = np.arange(len(categories))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    b1 = ax.bar(x - 1.5 * w, accs, w, label="Accuracy", color="#2b5c8f")
    b2 = ax.bar(x - 0.5 * w, precs, w, label="Macro Precision", color="#1f77b4")
    b3 = ax.bar(x + 0.5 * w, recs, w, label="Macro Recall", color="#2ca02c")
    b4 = ax.bar(x + 1.5 * w, f1s, w, label="Macro F1", color="#ff7f0e")

    for bar in b1:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_title(f"{dataset_name} — Clean vs. Moderate & Severe Degradations")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 114)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ext4_03_per_class_heatmap(
    clean_res: dict,
    sweep_rows: list[dict],
    selected_specs: dict,
    class_names: list[str],
    dataset_name: str,
    out_path: Path,
) -> None:
    row_labels = ["Clean"]
    matrix_rows = [[clean_res["per_class"][c]["f1-score"] * 100.0 for c in class_names]]

    for kind, spec in selected_specs.items():
        rows = sorted(
            [r for r in sweep_rows if r["degradation"] == kind],
            key=lambda r: r["severity_idx"],
        )
        for r in rows:
            row_labels.append(f"{spec.display_name} — {r['severity_label']}")
            matrix_rows.append([r["per_class"][c]["f1-score"] * 100.0 for c in class_names])

    mat = np.asarray(matrix_rows, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(10.5, max(6.0, len(row_labels) * 0.48)))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Per-Class F1-Score (%)", rotation=270, labelpad=15)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels([c.capitalize() for c in class_names], fontsize=10.5)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9.5)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                color="black" if 25 < val < 85 else ("white" if val <= 25 else "black"),
            )

    ax.set_title(f"{dataset_name} — Per-Emotion F1-Score Across All Degradation Levels", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ext4_04_degraded_gallery(
    pixels: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    ckpt_path: Path,
    test_idx: list[int],
    dataset_name: str,
    device: torch.device,
    out_path: Path,
) -> None:
    with allow_legacy_torch_load():
        ckpt = torch.load(ckpt_path, map_location=device)
    model = CombinedModel(num_classes=len(class_names)).to(device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["net"]
    model.load_state_dict(state_dict)
    model.eval()

    tf = T.Compose(
        [
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    sample_idx = test_idx[0]
    base_img = pixels[sample_idx]
    true_label = class_names[int(labels[sample_idx])].capitalize()

    variants = [
        ("Clean", "clean", 0.0),
        ("Blur (σ=1.0)", "gaussian_blur", 1.0),
        ("Blur (σ=3.0)", "gaussian_blur", 3.0),
        ("Dark (0.50×)", "reduced_brightness", 0.50),
        ("Dark (0.15×)", "reduced_brightness", 0.15),
        ("Noise (σ=0.05)", "gaussian_noise", 0.05),
        ("Noise (σ=0.15)", "gaussian_noise", 0.15),
    ]

    fig, axes = plt.subplots(1, len(variants), figsize=(2.4 * len(variants), 3.3))
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for ax, (title, kind, lvl) in zip(axes, variants):
            deg_img = apply_degradation(base_img, kind, lvl, rng=rng)
            x = tf(deg_img).unsqueeze(0).to(device)
            probs = torch.softmax(model(x), dim=1)[0]
            pred_idx = int(probs.argmax().item())
            conf = float(probs[pred_idx].item()) * 100.0
            pred_name = class_names[pred_idx].capitalize()
            ok = pred_name == true_label
            ax.imshow(deg_img)
            ax.set_title(
                f"{title}\nPred: {pred_name} ({conf:.0f}%)",
                fontsize=9,
                color="#2ca02c" if ok else "#d62728",
            )
            ax.axis("off")

    fig.suptitle(
        f"{dataset_name} — Visual Degradation Examples (True Emotion: {true_label})",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extension 4: Image Quality Degradation Robustness Evaluation")
    parser.add_argument("--h5-path", type=Path, default=Path("data/kmu-fed/kmu_mtcnn_224.h5"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--ckpt-pattern", type=str, default="kmu_10fold_fold*_best.pt")
    parser.add_argument("--num-folds", type=int, default=10)
    parser.add_argument("--reverse-fold1", action="store_true")
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--degradations",
        type=str,
        default="all",
        help="Comma-separated degradations or 'all': gaussian_blur,reduced_brightness,gaussian_noise",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/extension4_kmu"))
    args = parser.parse_args()

    if args.degradations.strip().lower() == "all":
        selected_specs = DEGRADATION_SPECS
    else:
        keys = [k.strip() for k in args.degradations.split(",") if k.strip()]
        for k in keys:
            if k not in DEGRADATION_SPECS:
                raise ValueError(f"Unknown degradation '{k}'. Choose from {list(DEGRADATION_SPECS)}")
        selected_specs = {k: DEGRADATION_SPECS[k] for k in keys}

    _configure_style()
    device = get_device()
    ckpt_paths = discover_checkpoints(args.ckpt_dir, args.ckpt_pattern)

    with h5py.File(args.h5_path, "r") as hf:
        pixels = hf["data_pixel"][:]
        labels = hf["data_label"][:]
        class_names = [
            c.decode("utf-8") if isinstance(c, bytes) else str(c)
            for c in hf["class_names"][:]
        ]

    with allow_legacy_torch_load():
        first_ckpt = torch.load(ckpt_paths[0], map_location="cpu")
    dataset_name = str(first_ckpt.get("dataset", "KMU-FED"))

    print(
        f"Extension 4 Evaluation | Dataset: {dataset_name} | Checkpoints: {len(ckpt_paths)} | Device: {device}"
    )

    clean_res = predict_condition(
        ckpt_paths,
        pixels,
        labels,
        args.num_folds,
        args.reverse_fold1,
        class_names,
        kind="clean",
        level=0.0,
        bs=args.bs,
        seed=args.seed,
        device=device,
    )
    print(
        f"[Clean Baseline] Acc: {clean_res['accuracy_pct']:.2f}% | "
        f"Macro-P: {clean_res['macro_precision']:.4f} | Macro-R: {clean_res['macro_recall']:.4f} | "
        f"Macro-F1: {clean_res['macro_f1']:.4f} (N={clean_res['n_samples']})"
    )

    sweep_rows: list[dict] = []
    for kind, spec in selected_specs.items():
        for sev_idx, (lvl, sev_label) in enumerate(zip(spec.levels, spec.severity_labels), start=1):
            res = predict_condition(
                ckpt_paths,
                pixels,
                labels,
                args.num_folds,
                args.reverse_fold1,
                class_names,
                kind=kind,
                level=lvl,
                bs=args.bs,
                seed=args.seed,
                device=device,
            )
            delta_acc = round(res["accuracy_pct"] - clean_res["accuracy_pct"], 2)
            delta_f1 = round((res["macro_f1"] - clean_res["macro_f1"]) * 100.0, 2)
            row = {
                "degradation": kind,
                "degradation_display": spec.display_name,
                "severity_idx": sev_idx,
                "severity_label": sev_label,
                "param_name": spec.param_name,
                "param_value": lvl,
                **res,
                "delta_acc_pct": delta_acc,
                "delta_macro_f1_pct": delta_f1,
            }
            sweep_rows.append(row)
            print(
                f"[{spec.display_name:18s} | {sev_label:16s}] "
                f"Acc: {res['accuracy_pct']:5.2f}% ({delta_acc:+6.2f}%) | "
                f"Macro-F1: {res['macro_f1']*100:5.2f}% ({delta_f1:+6.2f}%)"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Save tidy CSV summary
    csv_path = args.out_dir / "extension4_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "degradation",
                "severity_idx",
                "severity_label",
                "param_value",
                "n_samples",
                "accuracy_pct",
                "delta_acc_pct",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "delta_macro_f1_pct",
                "weighted_f1",
            ]
        )
        writer.writerow(
            [
                "clean",
                0,
                "Clean",
                0.0,
                clean_res["n_samples"],
                clean_res["accuracy_pct"],
                0.0,
                clean_res["macro_precision"],
                clean_res["macro_recall"],
                clean_res["macro_f1"],
                0.0,
                clean_res["weighted_f1"],
            ]
        )
        for r in sweep_rows:
            writer.writerow(
                [
                    r["degradation"],
                    r["severity_idx"],
                    r["severity_label"],
                    r["param_value"],
                    r["n_samples"],
                    r["accuracy_pct"],
                    r["delta_acc_pct"],
                    r["macro_precision"],
                    r["macro_recall"],
                    r["macro_f1"],
                    r["delta_macro_f1_pct"],
                    r["weighted_f1"],
                ]
            )

    # Save per-class CSV
    per_class_csv = args.out_dir / "extension4_per_class.csv"
    with per_class_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["degradation", "severity_label", "emotion", "precision", "recall", "f1_score", "support"])
        for c in class_names:
            pc = clean_res["per_class"][c]
            writer.writerow(["clean", "Clean", c, f"{pc['precision']:.4f}", f"{pc['recall']:.4f}", f"{pc['f1-score']:.4f}", int(pc["support"])])
        for r in sweep_rows:
            for c in class_names:
                pc = r["per_class"][c]
                writer.writerow([r["degradation"], r["severity_label"], c, f"{pc['precision']:.4f}", f"{pc['recall']:.4f}", f"{pc['f1-score']:.4f}", int(pc["support"])])

    summary = {
        "dataset": dataset_name,
        "checkpoints_evaluated": [p.name for p in ckpt_paths],
        "clean": clean_res,
        "degradations": sweep_rows,
        "figures_dir": str(fig_dir),
    }
    (args.out_dir / "extension4_summary.json").write_text(json.dumps(summary, indent=2))

    # Generate 4 Extension 4 figures
    plot_ext4_01_severity_curves(clean_res, sweep_rows, selected_specs, dataset_name, fig_dir / "ext4_01_severity_curves.png")
    plot_ext4_02_clean_vs_degraded_bars(clean_res, sweep_rows, selected_specs, dataset_name, fig_dir / "ext4_02_clean_vs_degraded_bars.png")
    plot_ext4_03_per_class_heatmap(clean_res, sweep_rows, selected_specs, class_names, dataset_name, fig_dir / "ext4_03_per_class_f1_heatmap.png")

    _, sample_test_idx = build_fold_indices(
        labels,
        fold=int(first_ckpt.get("fold", 1)),
        num_folds=int(first_ckpt.get("num_folds", args.num_folds)),
        reverse_fold1=bool(first_ckpt.get("reverse_fold1", args.reverse_fold1)),
    )
    plot_ext4_04_degraded_gallery(
        pixels,
        labels,
        class_names,
        ckpt_paths[0],
        sample_test_idx,
        dataset_name,
        device,
        fig_dir / "ext4_04_degraded_face_gallery.png",
    )

    print(f"\nExtension 4 complete! Saved results + 4 visual charts to {args.out_dir}")


if __name__ == "__main__":
    main()
