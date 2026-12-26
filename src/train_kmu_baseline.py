"""Clean, reproducible baseline training & evaluation script for ShuffViT-DFER on KMU-FED.

Uses the exact CombinedModel architecture from baseline/models/combmodel1.py,
supports CUDA (Kaggle), Apple Silicon MPS (Mac), and CPU, fixes random seeds,
and saves checkpoints + structured metrics for Extension 4.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import ssl
import sys
import time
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

# Allow importing baseline/models/combmodel1.py cleanly from repo root or Kaggle
REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = REPO_ROOT / "baseline"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from models.combmodel1 import CombinedModel  # noqa: E402

# Match baseline/combinemodelkmu.py for GitHub checkpoint downloads if needed
ssl._create_default_https_context = ssl._create_unverified_context

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def build_kmu_fold_indices(
    labels: np.ndarray, fold: int, num_folds: int = 10
) -> tuple[list[int], list[int]]:
    """Deterministic per-class contiguous 10-fold split matching baseline/KMU.py."""
    if not 1 <= fold <= num_folds:
        raise ValueError(f"fold must be between 1 and {num_folds}, got {fold}")

    test_indices: list[int] = []
    for cls in sorted(np.unique(labels)):
        cls_idx = np.where(labels == cls)[0]
        chunks = np.array_split(cls_idx, num_folds)
        test_indices.extend(chunks[fold - 1].tolist())

    test_set = set(test_indices)
    train_indices = [i for i in range(len(labels)) if i not in test_set]
    return train_indices, sorted(test_indices)


class KMUH5Dataset(Dataset):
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
    avg_loss = total_loss / max(1, len(y_true))
    acc = accuracy_score(y_true, y_pred)
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_conf": y_conf,
        "filenames": fnames,
        "ms_per_image": (infer_seconds / max(1, len(y_true))) * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate ShuffViT-DFER baseline on KMU-FED")
    parser.add_argument("--h5-path", type=Path, default=Path("data/kmu-fed/kmu_mtcnn_224.h5"))
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10, help="Use 10 for quick check, 90 for full paper run")
    parser.add_argument("--bs", type=int, default=64, help="Batch size (paper uses 128 on 16GB GPU)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (paper uses 0.001)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-blur-jitter",
        action="store_true",
        help="Disable train-time GaussianBlur & ColorJitter (useful for clean robustness analysis)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device} | Fold: {args.fold} | Epochs: {args.epochs} | BS: {args.bs} | LR: {args.lr}")

    with h5py.File(args.h5_path, "r") as hf:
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

    train_idx, test_idx = build_kmu_fold_indices(labels, fold=args.fold, num_folds=10)
    print(f"Fold {args.fold}: {len(train_idx)} train samples, {len(test_idx)} test samples")

    train_tf, eval_tf = build_transforms(include_paper_blur_jitter=not args.no_blur_jitter)
    train_ds = KMUH5Dataset(pixels, labels, filenames, train_idx, transform=train_tf)
    test_ds = KMUH5Dataset(pixels, labels, filenames, test_idx, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    orig_load = torch.load

    def _compat_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return orig_load(*a, **kw)

    torch.load = _compat_load
    try:
        model = CombinedModel(num_classes=len(class_names)).to(device)
    finally:
        torch.load = orig_load
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"kmu_fold{args.fold}_best.pt"

    best_acc = -1.0
    best_epoch = 0
    best_eval = None
    history: list[dict] = []

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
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
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "fold": args.fold,
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "class_names": class_names,
                    "seed": args.seed,
                    "paper_blur_jitter": not args.no_blur_jitter,
                },
                ckpt_path,
            )
            marker = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:5.2f}% | "
            f"Test Loss: {eval_res['loss']:.4f} Acc: {eval_res['accuracy']*100:5.2f}%{marker}"
        )

    total_sec = time.time() - t_start
    assert best_eval is not None

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        best_eval["y_true"], best_eval["y_pred"], average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        best_eval["y_true"], best_eval["y_pred"], average="weighted", zero_division=0
    )
    per_class = classification_report(
        best_eval["y_true"],
        best_eval["y_pred"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(best_eval["y_true"], best_eval["y_pred"]).tolist()

    metrics = {
        "dataset": "KMU-FED",
        "fold": args.fold,
        "epochs": args.epochs,
        "batch_size": args.bs,
        "learning_rate": args.lr,
        "seed": args.seed,
        "device": str(device),
        "paper_blur_jitter": not args.no_blur_jitter,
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
        "avg_epoch_seconds": round(total_sec / max(1, args.epochs), 2),
        "class_names": class_names,
        "confusion_matrix": cm,
        "per_class": {c: per_class[c] for c in class_names},
        "history": history,
    }

    metrics_path = args.out_dir / f"kmu_fold{args.fold}_clean_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    preds_path = args.out_dir / f"kmu_fold{args.fold}_clean_predictions.csv"
    with preds_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "true_label", "pred_label", "confidence", "correct"])
        for fn, yt, yp, conf in zip(
            best_eval["filenames"], best_eval["y_true"], best_eval["y_pred"], best_eval["y_conf"]
        ):
            writer.writerow([fn, class_names[yt], class_names[yp], f"{conf:.4f}", int(yt == yp)])

    print(f"\nDone in {total_sec:.1f}s! Best Fold {args.fold} Test Acc: {best_acc*100:.2f}% (epoch {best_epoch})")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")
    print(f"Saved preds:      {preds_path}")


if __name__ == "__main__":
    main()
