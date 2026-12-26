# ShuffViT-DFER Code Review — Extension 4 (Robustness to Image Quality Degradation)

Reimplementation and robustness evaluation of **ShuffViT-DFER** (*Shuffle Vision Transformer: Lightweight, Fast and Efficient Recognition of Driver's Facial Expression*) on **KMU-FED** (and optional **KDEF** check).

## Project Structure

```text
ShuffvitReview/
├── baseline/        # Reference ShuffViT-DFER code (cloned from upstream)
├── data/            # Local datasets (git-ignored — never pushed to GitHub)
│   ├── kmu-fed/     # KMU-FED images / preprocessed data
│   └── kdef/        # KDEF images / preprocessed data
├── src/             # Extension 4 code (degradations, evaluation, plotting)
├── outputs/         # Saved metrics (JSON/CSV), confusion matrices, and charts
├── notebooks/       # Final Kaggle presentation notebook & exports
├── .gitignore       # Keeps datasets, zip files, and large checkpoints out of Git
└── README.md
```

## Upstream Reference

- **Paper:** *Shuffle Vision Transformer: Lightweight, Fast and Efficient Recognition of Driver's Facial Expression* (IEEE AICAS 2024)
- **Baseline Repo:** `https://github.com/Ibtissam-SAADI/ShuffViT-DFER`
- **Pinned Commit:** `103ae6ec3baca7344be193e92c1b83e398e2057f` (stored directly in `baseline/` without a nested `.git` folder so this repo pushes cleanly to GitHub)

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
