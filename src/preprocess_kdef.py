"""Preprocess KDEF images with MTCNN face cropping into a 224x224 HDF5 file.

Supports both:
1. Official raw KDEF layout: KDEF/AF01/AF01AFFL.JPG ... BM35/BM35SUS.JPG (4,900 images),
   including the 2 documented KDEF filename errata:
     - AF31/AF31V.JPG -> sad (AF31SAHL.JPG, Swedish 'Vänster' = Left)
     - AM31/AM31H.JPG -> surprise (AM31SUHR.JPG, Swedish 'Höger' = Right)
2. Pre-grouped emotion folder layout (matching baseline/preprocess_KDEF.py):
   AFraid1, ANger1, DIsgust1, HAppy1, NEtural1/NEutral1, SAd1, SUrprise1.

Works identically on Mac/Linux/Windows and Kaggle.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps
from tqdm import tqdm

# Canonical class order matching baseline/preprocess_KDEF.py & baseline/confmatrixkdef.py (0..6)
CLASS_SPECS = [
    ("afraid", "AF", ["afraid", "afraid1"]),
    ("angry", "AN", ["angry", "anger", "anger1"]),
    ("disgust", "DI", ["disgust", "disgust1"]),
    ("happy", "HA", ["happy", "happy1"]),
    ("neutral", "NE", ["neutral", "neutral1", "netural1"]),
    ("sad", "SA", ["sad", "sad1", "sadness"]),
    ("surprise", "SU", ["surprise", "surprise1"]),
]

CODE_TO_CLASS = {code: (idx, name) for idx, (name, code, _) in enumerate(CLASS_SPECS)}

# Official KDEF CD-ROM errata where 2 files used Swedish angle letters and omitted emotion code
KNOWN_ERRATA_CODES = {
    "AF31V": "SA",  # Missing AF31SAHL.JPG in subject AF31
    "AM31H": "SU",  # Missing AM31SUHR.JPG in subject AM31
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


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


def crop_face_mtcnn(
    img: Image.Image,
    mtcnn: MTCNN,
    mtcnn_relaxed: MTCNN | None = None,
    target_size: int = 224,
    detect_max_side: int = 640,
    margin_ratio: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """Detect the highest-confidence face on a downscaled copy, crop full-res, resize to 224x224."""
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

    # Fallback: center square crop (important for extreme 90-degree profile KDEF angles)
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    crop = img.crop((left, top, left + side, top + side)).resize(
        (target_size, target_size), Image.BICUBIC
    )
    return np.asarray(crop, dtype=np.uint8), False


def collect_kdef_items(input_dir: Path) -> tuple[dict[int, list[Path]], list[str]]:
    """Collect image paths grouped by class index 0..6, sorted deterministically."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"KDEF input directory not found: {input_dir}")

    subdir_map = {d.name.lower(): d for d in input_dir.iterdir() if d.is_dir()}
    by_class: dict[int, list[Path]] = {idx: [] for idx in range(len(CLASS_SPECS))}
    errata_applied: list[str] = []

    # Case 1: Pre-grouped by emotion subfolders
    matched_emotion_dirs = 0
    for idx, (_, _, aliases) in enumerate(CLASS_SPECS):
        for alias in aliases:
            if alias in subdir_map:
                matched_emotion_dirs += 1
                files = sorted(
                    p
                    for p in subdir_map[alias].iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
                by_class[idx].extend(files)
                break

    if matched_emotion_dirs == len(CLASS_SPECS):
        return by_class, errata_applied

    # Case 2: Official raw KDEF subject folders (AF01..BM35)
    by_class = {idx: [] for idx in range(len(CLASS_SPECS))}
    all_imgs = sorted(
        (
            p
            for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ),
        key=lambda p: (p.parent.name.upper(), p.name.upper()),
    )

    unmatched: list[str] = []
    for img_path in all_imgs:
        stem = img_path.stem.upper()
        code = stem[4:6]
        if code not in CODE_TO_CLASS and stem in KNOWN_ERRATA_CODES:
            code = KNOWN_ERRATA_CODES[stem]
            errata_applied.append(f"{img_path.parent.name}/{img_path.name} -> {code}")
        if code in CODE_TO_CLASS:
            cls_idx, _ = CODE_TO_CLASS[code]
            by_class[cls_idx].append(img_path)
        else:
            unmatched.append(str(img_path.relative_to(input_dir)))

    if unmatched:
        raise ValueError(
            f"Found {len(unmatched)} KDEF images with unrecognized emotion code: {unmatched[:10]}"
        )

    return by_class, errata_applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess KDEF dataset with MTCNN")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/kdef/KDEF_and_AKDEF/KDEF"),
        help="Path to raw KDEF folder (containing AF01..BM35 or emotion folders)",
    )
    parser.add_argument(
        "--output-h5",
        type=Path,
        default=Path("data/kdef/kdef_mtcnn_224.h5"),
        help="Output HDF5 file path",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("outputs/kdef_preprocess_summary.json"),
        help="Path to write preprocessing summary JSON",
    )
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    t0 = time.time()
    by_class, errata_applied = collect_kdef_items(args.input_dir)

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

    for label_idx, (canon_name, _, _) in enumerate(CLASS_SPECS):
        paths = by_class[label_idx]
        class_counts[canon_name] = len(paths)
        for fpath in tqdm(paths, desc=f"{canon_name:8s}", leave=True):
            rel_name = f"{canon_name}/{fpath.name}"
            with Image.open(fpath) as im:
                rgb = im.convert("RGB")
                cropped, detected = crop_face_mtcnn(
                    rgb, mtcnn, mtcnn_relaxed=mtcnn_relaxed, target_size=args.img_size
                )
            data_x.append(cropped)
            data_y.append(label_idx)
            filenames.append(rel_name)
            if detected:
                detected_count += 1
            else:
                fallback_count += 1
                fallback_files.append(rel_name)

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
        "errata_applied": errata_applied,
        "mtcnn_detected": detected_count,
        "center_crop_fallback": fallback_count,
        "fallback_examples": fallback_files[:10],
        "elapsed_seconds": round(elapsed, 2),
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2))

    print("\nKDEF preprocessing complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
