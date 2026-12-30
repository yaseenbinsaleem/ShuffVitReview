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

## Extension 4 Overview & Workflow

### Official Objectives
1. **Baseline Reproduction (KMU-FED 10-Fold CV):** Reimplement the unmodified ShuffViT-DFER architecture and reproduce its clean 10-fold performance on **KMU-FED** (comparing against the paper's `97.273%`). *(KDEF is optional and not required by the Extension 4 specification.)*
2. **Controlled Test-Time Degradations (5 Severity Levels Each):** Keep trained fold checkpoints fixed and apply controlled distortions **only to test images**:
   - **Gaussian blur** (increasing kernel size / $\sigma$, simulating out-of-focus or motion-blurred cabin cameras)
   - **Reduced brightness** (decreasing brightness factor $\gamma / \alpha$, simulating night / low-light driving)
   - **Gaussian noise** (increasing additive pixel noise $\sigma$, simulating sensor noise in low-light IR/NIR cameras)
3. **Clean vs. Degraded Quantitative Comparison (10-Fold Mean ± Std):**
   - Overall **Accuracy**, **Macro/Weighted Precision**, **Recall**, and **F1-Score**
   - **Per-class recognition performance** (Precision, Recall, F1 per emotion across severities to identify which expressions degrade fastest)
   - **Distortion & severity ranking** (absolute accuracy drop $\Delta\text{Acc}$ and relative retention $\text{Acc}_{\text{deg}} / \text{Acc}_{\text{clean}}$ across distortion types and severity levels)
4. **Prediction Reliability & Failure Analysis:**
   - **Confidence & calibration under degradation:** Mean softmax confidence on correct vs. misclassified samples and **prediction flip rate** (how often clean predictions change under distortion, and whether the model becomes dangerously overconfident when wrong)
   - **Training-augmentation insight:** Analyze how the paper's built-in training augmentations (`GaussianBlur` + `ColorJitter`, with *no* Gaussian noise) affect robustness across the three distortion types
   - **Visual diagnostics:** Sample face grid across severity levels, severity degradation curves, per-class F1 heatmaps, and side-by-side Clean vs. Degraded confusion matrices

## Local → GitHub → Kaggle Workflow

- **Local (Antigravity):** Organize code, preprocess `kmu_mtcnn_224.h5`, run 1-fold smoke test, and build `src/` scripts for 10-fold baseline + Extension 4 degradation evaluation & plotting.
- **GitHub:** Push code, `src/`, `notebooks/`, and metric/chart summaries (datasets and `.h5`/`.pt` files are ignored by `.gitignore`).
- **Kaggle GPU:** Upload `kmu_mtcnn_224.h5` (159 MB) as a private Kaggle Dataset, clone this repo, run 10-fold KMU-FED baseline training once (saving all 10 fold checkpoints), evaluate all Extension 4 degradations across all 10 folds, and export the final presentation notebook (+ HTML/PDF backup).
