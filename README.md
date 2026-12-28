# ShuffViT-DFER Code Review — Extension 4 (Robustness to Image Quality Degradation)

Reimplementation and robustness evaluation of **ShuffViT-DFER** (*Shuffle Vision Transformer: Lightweight, Fast and Efficient Recognition of Driver's Facial Expression*) on **KMU-FED** (and optional **KDEF** check).

## Project Structure

```text
ShuffvitReview/
├── baseline/        # Reference ShuffViT-DFER code (cloned from upstream)
├── data/            # Local datasets (git-ignored — never pushed to GitHub)
│   ├── kmu-fed/     # KMU-FED images / preprocessed data
│   └── kdef/        # KDEF images / preprocessed data
├── src/             # Clean, reproducible preprocessing, multi-fold runner & Extension 4 scripts
│   ├── preprocess_kmu.py      # MTCNN face crop -> data/kmu-fed/kmu_mtcnn_224.h5 (1,106 imgs, 6 classes)
│   ├── preprocess_kdef.py     # MTCNN face crop -> data/kdef/kdef_mtcnn_224.h5 (4,900 imgs, 7 classes)
│   ├── run_baseline_folds.py  # Unified multi-fold trainer/evaluator for KMU-FED & KDEF
│   ├── aggregate_folds.py     # Multi-fold aggregator (mean/std, pooled OOF report & confusion matrices)
│   └── train_kmu_baseline.py  # Standalone single-fold KMU-FED smoke-test script
├── outputs/         # Saved metrics (JSON/CSV), confusion matrices, and charts
├── notebooks/       # Final Kaggle presentation notebook & exports
├── .gitignore       # Keeps datasets, zip files, and large checkpoints out of Git
└── README.md
```

## Upstream Reference

- **Paper:** *Shuffle Vision Transformer: Lightweight, Fast and Efficient Recognition of Driver's Facial Expression* (IEEE AICAS 2024)
- **Baseline Repo:** `https://github.com/Ibtissam-SAADI/ShuffViT-DFER`
- **Pinned Commit:** `103ae6ec3baca7344be193e92c1b83e398e2057f` (stored directly in `baseline/` without a nested `.git` folder so this repo pushes cleanly to GitHub)

## Paper Evaluation Protocols & Multi-Fold Commands

| Dataset | Images / Classes | Paper Protocol (Verified in `baseline/`) | Paper Reported Acc | Default Runner Command |
| :--- | :--- | :--- | :--- | :--- |
| **KMU-FED** | 1,106 / 6 | **10-fold cross-validation** (`10fold.py` + `confmatrixkmu.py`), 90 epochs, `bs=128`, `lr=0.001` | **97.273%** | `python src/run_baseline_folds.py --dataset kmu` |
| **KDEF** | 4,900 / 7 | **Single 80:20 split** (Fold 1 of 5 in `KDEF.py` + `confmatrixkdef.py`), 400 epochs, `bs=32`, `lr=0.0001` | **92.441%** | `python src/run_baseline_folds.py --dataset kdef` |

### Useful Runner Flags (Local & Kaggle)

```bash
# 1. Preprocess raw datasets once into 224x224 MTCNN-cropped HDF5 files
python src/preprocess_kmu.py
python src/preprocess_kdef.py

# 2. Full KMU-FED 10-fold CV (90 epochs/fold; resumable across Kaggle sessions with --skip-existing)
python src/run_baseline_folds.py --dataset kmu --folds 1-10 --epochs 90 --bs 128 --lr 0.001 --skip-existing

# 3. Paper-faithful KDEF 80:20 split (Fold 1 of 5, 400 epochs)
python src/run_baseline_folds.py --dataset kdef --num-folds 5 --folds 1 --epochs 400 --bs 32 --lr 0.0001

# 4. Optional: Run full 5-fold or 10-fold CV on KDEF
python src/run_baseline_folds.py --dataset kdef --num-folds 5 --folds 1-5 --skip-existing
python src/run_baseline_folds.py --dataset kdef --num-folds 10 --folds 1-10 --skip-existing

# 5. Re-aggregate any completed fold directory standalone
python src/aggregate_folds.py --exp-dir outputs/kmu_10fold
```

## Extension 4 Overview

1. **Baseline Reproduction:** Run the unmodified ShuffViT-DFER model on clean KMU-FED test images and compare against the paper's reported numbers.
2. **Controlled Degradations (Test Split Only):**
   - Gaussian blur
   - Reduced brightness
   - Gaussian noise
3. **Evaluation & Visuals:** Compare Clean vs. Degraded performance using accuracy, precision, recall, F1-score, per-class metrics, severity curves, and confusion matrices.

## Local → GitHub → Kaggle Workflow

- **Local (Antigravity):** Organize code, inspect/fix data loaders, run a quick 1-fold smoke test, and build `src/` modules.
- **GitHub:** Push code, `src/`, `notebooks/`, and small metric/chart summaries (datasets and `.h5`/`.pt` files are automatically ignored by `.gitignore`).
- **Kaggle:** Upload `kmu-fed` (and optionally `kdef`) as private Kaggle Datasets, pull this repo (or copy the clean scripts into `notebooks/`), run full training/evaluation on Kaggle GPU, and export the final presentation notebook (+ HTML/PDF backup).
