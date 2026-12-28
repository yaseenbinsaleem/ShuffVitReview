"""Preprocess KMU-FED images with MTCNN face cropping into a 224x224 HDF5 file.

Works both locally (Mac/Linux/Windows) and on Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps
from tqdm import tqdm


@contextmanager
def allow_legacy_torch_load():
    """Allow loading legacy PyTorch <1.6 checkpoints bundled with facenet-pytorch."""
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_load

# Canonical class order matching baseline/preprocess_kmu.py (0..5)
CLASS_SPECS = [
    ("angry", ["angry", "anger"]),
    ("disgust", ["disgust"]),
    ("fear", ["fear"]),
    ("happy", ["happy"]),
    ("sad", ["sad", "sadness"]),
    ("surprise", ["surprise"]),
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_class_dir(input_dir: Path, aliases: list[str]) -> Path:
    for alias in aliases:
        candidate = input_dir / alias
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find any folder matching {aliases} inside {input_dir}"
    )


def crop_face_mtcnn(
    img: Image.Image,
    mtcnn: MTCNN,
    mtcnn_relaxed: MTCNN | None = None,
    target_size: int = 224,
    detect_max_side: int = 640,
    margin_ratio: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """Detect the largest face on a downscaled copy, crop on full-res, resize to 224x224."""
    w, h = img.size
    scale = min(1.0, detect_max_side / max(w, h))
    if scale < 1.0:
        small = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)
    else:
        small = img

    boxes, probs = mtcnn.detect(small)
    if (boxes is None or len(boxes) == 0) and mtcnn_relaxed is not None:
        boxes, probs = mtcnn_relaxed.detect(small)
    if (boxes is None or len(boxes) == 0) and mtcnn_relaxed is not None:
        boxes, probs = mtcnn_relaxed.detect(ImageOps.autocontrast(small))

    if boxes is not None and len(boxes) > 0:
        # Pick highest-confidence (or largest) detected face
        best_idx = int(np.argmax(probs)) if probs is not None else 0
        x1, y1, x2, y2 = boxes[best_idx] / scale
        bw, bh = x2 - x1, y2 - y1
        mx, my = bw * margin_ratio, bh * margin_ratio
        x1 = max(0, int(round(x1 - mx)))
        y1 = max(0, int(round(y1 - my)))
        x2 = min(w, int(round(x2 + mx)))
        y2 = min(h, int(round(y2 + my)))
        if x2 > x1 + 10 and y2 > y1 + 10:
            crop = img.crop((x1, y1, x2, y2)).resize(
                (target_size, target_size), Image.BICUBIC
            )
            return np.asarray(crop, dtype=np.uint8), True

    # Fallback: center square crop
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    crop = img.crop((left, top, left + side, top + side)).resize(
        (target_size, target_size), Image.BICUBIC
    )
    return np.asarray(crop, dtype=np.uint8), False


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess KMU-FED with MTCNN")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/kmu-fed/kmu-fed"),
        help="Folder containing the 6 emotion subfolders",
    )
    parser.add_argument(
        "--output-h5",
        type=Path,
        default=Path("data/kmu-fed/kmu_mtcnn_224.h5"),
        help="Output HDF5 file path",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("outputs/kmu_preprocess_summary.json"),
        help="Path to write preprocessing summary JSON",
    )
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    t0 = time.time()
    with allow_legacy_torch_load():
        mtcnn = MTCNN(keep_all=True, device="cpu")
        mtcnn_relaxed = MTCNN(
            keep_all=True, device="cpu", thresholds=[0.4, 0.5, 0.5], min_face_size=15
        )

    data_x: list[np.ndarray] = []
    data_y: list[int] = []
    filenames: list[str] = []
    class_counts: dict[str, int] = {}
    detected_count = 0
    fallback_count = 0
    fallback_files: list[str] = []

    for label_idx, (canon_name, aliases) in enumerate(CLASS_SPECS):
        cls_dir = find_class_dir(args.input_dir, aliases)
        files = sorted(
            f for f in os.listdir(cls_dir) if Path(f).suffix.lower() in IMAGE_EXTS
        )
        class_counts[canon_name] = len(files)

        for fname in tqdm(files, desc=f"{canon_name:8s}", leave=True):
            fpath = cls_dir / fname
            with Image.open(fpath) as im:
                rgb = im.convert("RGB")
                cropped, detected = crop_face_mtcnn(
                    rgb, mtcnn, mtcnn_relaxed=mtcnn_relaxed, target_size=args.img_size
                )
            data_x.append(cropped)
            data_y.append(label_idx)
            filenames.append(f"{canon_name}/{fname}")
            if detected:
                detected_count += 1
            else:
                fallback_count += 1
                fallback_files.append(f"{canon_name}/{fname}")

    x_arr = np.stack(data_x, axis=0)
    y_arr = np.asarray(data_y, dtype=np.int64)
    class_names = [c[0] for c in CLASS_SPECS]

    args.output_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output_h5, "w") as hf:
        hf.create_dataset("data_pixel", data=x_arr, dtype="uint8")
        hf.create_dataset("data_label", data=y_arr, dtype="int64")
        str_dt = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("filenames", data=np.asarray(filenames, dtype=object), dtype=str_dt)
        hf.create_dataset("class_names", data=np.asarray(class_names, dtype=object), dtype=str_dt)

    elapsed = time.time() - t0
    summary = {
        "input_dir": str(args.input_dir),
        "output_h5": str(args.output_h5),
        "total_images": int(len(y_arr)),
        "image_shape": list(x_arr.shape),
        "class_counts": class_counts,
        "mtcnn_detected": detected_count,
        "center_crop_fallback": fallback_count,
        "fallback_examples": fallback_files[:10],
        "elapsed_seconds": round(elapsed, 2),
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2))

    print("\nPreprocessing complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
