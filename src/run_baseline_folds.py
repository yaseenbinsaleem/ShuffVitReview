"""Unified multi-fold baseline runner for ShuffViT-DFER on KMU-FED and KDEF.

Paper-faithful defaults (overridable via CLI flags):
- KMU-FED (--dataset kmu):
    10-fold cross-validation (--num-folds 10 --folds 1-10), 90 epochs, bs=128, lr=0.001
    (matches baseline/10fold.py + baseline/combinemodelkmu.py; paper reports 97.273%)
- KDEF (--dataset kdef):
    Single 80:20 split / Fold 1 of 5 (--num-folds 5 --folds 1), 400 epochs, bs=32, lr=0.0001
    (matches baseline/README.md + baseline/KDEF.py + baseline/confmatrixkdef.py; paper reports 92.441%).
    You can also run all 5 folds (--folds 1-5) or 10-fold CV (--num-folds 10 --folds 1-10)!

Supports CUDA (including dual-GPU DataParallel on Kaggle 2xT4 via --multi-gpu),
Apple Silicon MPS, and CPU, plus --skip-existing for resumable multi-session runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import ssl
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = REPO_ROOT / "baseline"
SRC_DIR = REPO_ROOT / "src"
for p in (str(BASELINE_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from aggregate_folds import aggregate_experiment_dir  # noqa: E402
from models.combmodel1 import CombinedModel  # noqa: E402

ssl._create_default_https_context = ssl._create_unverified_context

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATASET_PRESETS = {
    "kmu": {
        "display_name": "KMU-FED",
        "default_h5": Path("data/kmu-fed/kmu_mtcnn_224.h5"),
        "default_num_folds": 10,
        "default_folds": "1-10",
        "default_epochs": 90,
        "default_bs": 128,
        "default_eval_bs": 32,
        "default_lr": 0.001,
        "reverse_fold1": False,  # KMU.py: fold 1..9 take chunks 0..8, fold 10 takes last chunk
    },
    "kdef": {
        "display_name": "KDEF",
        "default_h5": Path("data/kdef/kdef_mtcnn_224.h5"),
        "default_num_folds": 5,  # 80:20 split in baseline/KDEF.py
        "default_folds": "1",    # baseline/README.md & confmatrixkdef.py evaluate fold 1 only
        "default_epochs": 400,
        "default_bs": 32,
        "default_eval_bs": 32,
        "default_lr": 0.0001,
        "reverse_fold1": True,   # KDEF.py: fold 1 takes the last 20% chunk of each class
    },
}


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_folds_spec(spec: str, num_folds: int) -> list[int]:
    """Parse fold specifications like '1', '1-10', '1,3,5', '6-10', or 'all'."""
    s = spec.strip().lower()
    if s == "all":
        return list(range(1, num_folds + 1))

    folds: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_str, b_str = part.split("-", 1)
            a, b = int(a_str), int(b_str)
            if a > b:
                raise ValueError(f"Invalid fold range '{part}'")
            folds.update(range(a, b + 1))
        else:
            folds.add(int(part))

    ordered = sorted(folds)
    for f in ordered:
        if not 1 <= f <= num_folds:
            raise ValueError(f"Fold {f} is out of range for num_folds={num_folds}")
    return ordered


def build_fold_indices(
    labels: np.ndarray,
    fold: int,
    num_folds: int,
    reverse_fold1: bool = False,
) -> tuple[list[int], list[int]]:
    """Deterministic per-class contiguous K-fold split matching baseline KMU.py / KDEF.py.

    Every fold 1..num_folds is mutually exclusive and collectively covers 100% of samples.
    When reverse_fold1=True (matching baseline/KDEF.py), fold 1 selects the LAST chunk of
    each sorted class, while folds 2..K select chunks 0..K-2.
    """
    if not 1 <= fold <= num_folds:
        raise ValueError(f"fold must be in [1, {num_folds}], got {fold}")

    if reverse_fold1:
        chunk_idx = (num_folds - 1) if fold == 1 else (fold - 2)
    else:
        chunk_idx = fold - 1

    test_indices: list[int] = []
    for cls in sorted(np.unique(labels)):
        cls_idx = np.where(labels == cls)[0]
        chunks = np.array_split(cls_idx, num_folds)
        test_indices.extend(chunks[chunk_idx].tolist())

    test_set = set(test_indices)
    train_indices = [i for i in range(len(labels)) if i not in test_set]
    return train_indices, sorted(test_indices)


class FERH5Dataset(Dataset):
    def __init__(
        self,
        pixels: np.ndarray,
        labels: np.ndarray,
        filenames: list[str],
        indices: list[int],
        transform=None,
    ) -> None:
        self.pixels = pixels[indices]
        self.labels = labels[indices]
        self.filenames = [filenames[i] for i in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.pixels[idx]
        target = int(self.labels[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, target, self.filenames[idx]


def build_transforms(include_paper_blur_jitter: bool = True):
    train_ops = [
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(40),
    ]
    if include_paper_blur_jitter:
        train_ops.extend(
            [
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                T.RandomAffine(degrees=40, scale=(0.3, 1.1), shear=0.15),
                T.GaussianBlur(kernel_size=5),
            ]
        )
    else:
        train_ops.append(T.RandomAffine(degrees=40, scale=(0.7, 1.1), shear=0.15))

    train_ops.extend([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    eval_ops = [
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(train_ops), T.Compose(eval_ops)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    y_conf: list[float] = []
    fnames: list[str] = []

    t0 = time.perf_counter()
    for inputs, targets, batch_fnames in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * targets.size(0)

        probs = torch.softmax(outputs, dim=1)
        confs, preds = torch.max(probs, dim=1)

        y_true.extend(targets.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        y_conf.extend(confs.cpu().tolist())
        fnames.extend(batch_fnames)

    infer_seconds = time.perf_counter() - t0
    return {
        "loss": total_loss / max(1, len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_conf": y_conf,
        "filenames": fnames,
        "ms_per_image": (infer_seconds / max(1, len(y_true))) * 1000.0,
    }


def unwrap_state_dict(model: nn.Module) -> dict:
    if isinstance(model, nn.DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def train_single_fold(
    *,
    dataset_key: str,
    dataset_display: str,
    pixels: np.ndarray,
    labels: np.ndarray,
    filenames: list[str],
    class_names: list[str],
    fold: int,
    num_folds: int,
    reverse_fold1: bool,
    epochs: int,
    bs: int,
    eval_bs: int,
    lr: float,
    seed: int,
    no_blur_jitter: bool,
    num_workers: int,
    multi_gpu: bool,
    patience: int,
    resume: bool,
    exp_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> Path:
    metrics_path = exp_dir / f"fold{fold}_clean_metrics.json"
    preds_path = exp_dir / f"fold{fold}_clean_predictions.csv"
    ckpt_path = ckpt_dir / f"{dataset_key}_{num_folds}fold_fold{fold}_best.pt"
    last_ckpt_path = ckpt_dir / f"{dataset_key}_{num_folds}fold_fold{fold}_last.pt"

    set_seed(seed + fold)
    train_idx, test_idx = build_fold_indices(
        labels, fold=fold, num_folds=num_folds, reverse_fold1=reverse_fold1
    )
    print(
        f"\n{'=' * 72}\n"
        f"[{dataset_display}] Fold {fold}/{num_folds} | Train: {len(train_idx)} | Test: {len(test_idx)} | "
        f"Epochs: {epochs} | BS: {bs} | LR: {lr} | Device: {device}\n"
        f"{'=' * 72}"
    )

    train_tf, eval_tf = build_transforms(include_paper_blur_jitter=not no_blur_jitter)
    train_ds = FERH5Dataset(pixels, labels, filenames, train_idx, transform=train_tf)
    test_ds = FERH5Dataset(pixels, labels, filenames, test_idx, transform=eval_tf)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )

    with allow_legacy_torch_load():
        model: nn.Module = CombinedModel(num_classes=len(class_names)).to(device)

    if multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_epoch = 1
    best_acc = -1.0
    best_epoch = 0
    best_eval = None
    no_improve_epochs = 0
    history: list[dict] = []

    if resume and last_ckpt_path.is_file():
        with allow_legacy_torch_load():
            last_state = torch.load(last_ckpt_path, map_location=device)
        target_mod = model.module if isinstance(model, nn.DataParallel) else model
        target_mod.load_state_dict(last_state["model_state_dict"])
        optimizer.load_state_dict(last_state["optimizer_state_dict"])
        start_epoch = int(last_state["epoch"]) + 1
        best_acc = float(last_state.get("best_acc", -1.0))
        best_epoch = int(last_state.get("best_epoch", 0))
        no_improve_epochs = int(last_state.get("no_improve_epochs", 0))
        history = list(last_state.get("history", []))
        print(
            f"[Resume] Loaded {last_ckpt_path} — resuming at epoch {start_epoch}/{epochs} "
            f"(best so far: {best_acc * 100:.2f}% at epoch {best_epoch})"
        )

    t_start = time.time()
    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets, _ in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        eval_res = evaluate(model, test_loader, criterion, device)
        ep_sec = time.time() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "test_loss": round(eval_res["loss"], 4),
                "test_acc": round(eval_res["accuracy"], 4),
                "epoch_seconds": round(ep_sec, 2),
            }
        )

        marker = ""
        if eval_res["accuracy"] > best_acc:
            best_acc = eval_res["accuracy"]
            best_epoch = epoch
            best_eval = eval_res
            no_improve_epochs = 0
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": unwrap_state_dict(model),
                    "dataset": dataset_display,
                    "dataset_key": dataset_key,
                    "fold": fold,
                    "num_folds": num_folds,
                    "reverse_fold1": reverse_fold1,
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "class_names": class_names,
                    "seed": seed + fold,
                    "paper_blur_jitter": not no_blur_jitter,
                },
                ckpt_path,
            )
            marker = " *BEST*"
        else:
            no_improve_epochs += 1

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": unwrap_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_acc": best_acc,
                "best_epoch": best_epoch,
                "no_improve_epochs": no_improve_epochs,
                "history": history,
            },
            last_ckpt_path,
        )

        if epoch == 1 or epoch == epochs or epoch % 5 == 0 or marker:
            print(
                f"Fold {fold:02d} | Epoch {epoch:03d}/{epochs} ({ep_sec:4.1f}s) | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:5.2f}% | "
                f"Test Loss: {eval_res['loss']:.4f} Acc: {eval_res['accuracy'] * 100:5.2f}%{marker}"
            )

        if patience > 0 and no_improve_epochs >= patience:
            print(
                f"Early stopping Fold {fold:02d} at epoch {epoch} "
                f"(no test accuracy improvement for {patience} epochs; best={best_acc * 100:.2f}% at epoch {best_epoch})"
            )
            break

    total_sec = time.time() - t_start
    if best_eval is None:
        if ckpt_path.is_file():
            with allow_legacy_torch_load():
                best_state = torch.load(ckpt_path, map_location=device)
            target_mod = model.module if isinstance(model, nn.DataParallel) else model
            target_mod.load_state_dict(best_state["model_state_dict"])
        best_eval = evaluate(model, test_loader, criterion, device)
        best_acc = float(best_eval["accuracy"])

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        best_eval["y_true"], best_eval["y_pred"], average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        best_eval["y_true"], best_eval["y_pred"], average="weighted", zero_division=0
    )
    per_class = classification_report(
        best_eval["y_true"],
        best_eval["y_pred"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(
        best_eval["y_true"], best_eval["y_pred"], labels=list(range(len(class_names)))
    ).tolist()

    metrics = {
        "dataset": dataset_display,
        "dataset_key": dataset_key,
        "fold": fold,
        "num_folds": num_folds,
        "reverse_fold1": reverse_fold1,
        "epochs": epochs,
        "batch_size": bs,
        "learning_rate": lr,
        "seed": seed + fold,
        "device": str(device),
        "paper_blur_jitter": not no_blur_jitter,
        "train_samples": len(train_idx),
        "test_samples": len(test_idx),
        "best_epoch": best_epoch,
        "best_test_accuracy": round(best_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "ms_per_image": round(float(best_eval["ms_per_image"]), 3),
        "total_train_seconds": round(total_sec, 2),
        "avg_epoch_seconds": round(total_sec / max(1, epochs), 2),
        "class_names": class_names,
        "confusion_matrix": cm,
        "per_class": {c: per_class[c] for c in class_names},
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }

    exp_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    with preds_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "filename", "true_label", "pred_label", "confidence", "correct"])
        for fn, yt, yp, conf in zip(
            best_eval["filenames"], best_eval["y_true"], best_eval["y_pred"], best_eval["y_conf"]
        ):
            writer.writerow([fold, fn, class_names[yt], class_names[yp], f"{conf:.4f}", int(yt == yp)])

    print(
        f"-> Fold {fold}/{num_folds} complete in {total_sec:.1f}s | "
        f"Best Test Acc: {best_acc * 100:.2f}% (epoch {best_epoch}) | Macro-F1: {macro_f1:.4f}"
    )
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-fold ShuffViT-DFER baseline on KMU-FED or KDEF and aggregate results"
    )
    parser.add_argument(
        "--dataset",
        choices=["kmu", "kdef"],
        default="kmu",
        help="Dataset preset: 'kmu' (default 10-fold CV) or 'kdef' (default 80:20 Fold 1 of 5)",
    )
    parser.add_argument("--h5-path", type=Path, default=None, help="Override path to preprocessed .h5 file")
    parser.add_argument("--num-folds", type=int, default=None, help="Total CV folds K (default: 10 for kmu, 5 for kdef)")
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Which folds to run, e.g. '1-10', '1', '1-5', '6-10', 'all' (default: '1-10' for kmu, '1' for kdef)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Epochs per fold (default: 90 for kmu, 400 for kdef)")
    parser.add_argument("--bs", type=int, default=None, help="Train batch size (default: 128 for kmu, 32 for kdef)")
    parser.add_argument("--eval-bs", type=int, default=None, help="Eval batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 0.001 for kmu, 0.0001 for kdef)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (use 2 on Kaggle GPU)")
    parser.add_argument("--multi-gpu", action="store_true", help="Enable DataParallel when >1 CUDA GPU is available")
    parser.add_argument("--no-blur-jitter", action="store_true", help="Disable train-time GaussianBlur & ColorJitter")
    parser.add_argument("--patience", type=int, default=0, help="Early-stop patience in epochs (0 = disabled)")
    parser.add_argument("--resume", action="store_true", help="Resume training from *_last.pt checkpoint if present")
    parser.add_argument("--skip-existing", action="store_true", help="Skip folds whose clean_metrics.json already exists")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=None,
        help="Experiment output directory (default: outputs/{dataset}_{num_folds}fold[_noblur])",
    )
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/checkpoints"))
    args = parser.parse_args()

    preset = DATASET_PRESETS[args.dataset]
    h5_path = args.h5_path or preset["default_h5"]
    num_folds = args.num_folds or preset["default_num_folds"]
    folds_spec = args.folds or (
        preset["default_folds"] if num_folds == preset["default_num_folds"] else "all"
    )
    epochs = args.epochs or preset["default_epochs"]
    bs = args.bs or preset["default_bs"]
    eval_bs = args.eval_bs or preset["default_eval_bs"]
    lr = args.lr or preset["default_lr"]
    reverse_fold1 = preset["reverse_fold1"] and (num_folds == 5)

    suffix = "_noblur" if args.no_blur_jitter else ""
    exp_dir = args.exp_dir or Path("outputs") / f"{args.dataset}_{num_folds}fold{suffix}"

    target_folds = parse_folds_spec(folds_spec, num_folds)
    device = get_device()

    with h5py.File(h5_path, "r") as hf:
        pixels = hf["data_pixel"][:]
        labels = hf["data_label"][:]
        filenames = [
            f.decode("utf-8") if isinstance(f, bytes) else str(f)
            for f in hf["filenames"][:]
        ]
        class_names = [
            c.decode("utf-8") if isinstance(c, bytes) else str(c)
            for c in hf["class_names"][:]
        ]

    print(
        f"Loaded {preset['display_name']} from {h5_path}: {pixels.shape} | Classes: {class_names}\n"
        f"Protocol: num_folds={num_folds}, target_folds={target_folds}, epochs={epochs}, bs={bs}, lr={lr}\n"
        f"Output directory: {exp_dir}"
    )

    t_all = time.time()
    for fold in target_folds:
        metrics_file = exp_dir / f"fold{fold}_clean_metrics.json"
        if args.skip_existing and metrics_file.is_file():
            print(f"[Skip] Fold {fold}/{num_folds} already exists at {metrics_file}")
            continue
        train_single_fold(
            dataset_key=args.dataset,
            dataset_display=preset["display_name"],
            pixels=pixels,
            labels=labels,
            filenames=filenames,
            class_names=class_names,
            fold=fold,
            num_folds=num_folds,
            reverse_fold1=reverse_fold1,
            epochs=epochs,
            bs=bs,
            eval_bs=eval_bs,
            lr=lr,
            seed=args.seed,
            no_blur_jitter=args.no_blur_jitter,
            num_workers=args.num_workers,
            multi_gpu=args.multi_gpu,
            patience=args.patience,
            resume=args.resume,
            exp_dir=exp_dir,
            ckpt_dir=args.ckpt_dir,
            device=device,
        )

    summary = aggregate_experiment_dir(exp_dir, h5_path=h5_path)
    elapsed_min = (time.time() - t_all) / 60.0
    print(
        f"\n{'#' * 72}\n"
        f"{summary['dataset']} Summary ({summary['num_completed_folds']}/{summary['num_folds_configured']} folds) "
        f"— finished in {elapsed_min:.1f} min\n"
        f"  Mean Fold Acc:  {summary['mean_accuracy_pct']:.3f}% +/- {summary['std_accuracy_pct']:.3f}%\n"
        f"  Pooled OOF Acc: {summary['pooled_accuracy_pct']:.3f}% (N={summary['pooled_total_test_samples']})\n"
        f"  Mean Macro-F1:  {summary['mean_macro_f1']:.4f}\n"
        f"  Summary JSON:   {exp_dir / 'summary_metrics.json'}\n"
        f"  Per-fold CSV:   {exp_dir / 'per_fold_table.csv'}\n"
        f"  Figures folder: {exp_dir / 'figures'} (7 PNG charts generated!)\n"
        f"{'#' * 72}"
    )


if __name__ == "__main__":
    main()
