# ShuffViT-DFER Code Review & Presentation Notes (Extension 4)

Living document for next week's code review and Q&A preparation.

---

## 1. Baseline Reproduction Summary (Step 1)

| Dataset | Protocol | Our Accuracy | Paper Accuracy | Difference |
| :--- | :--- | :---: | :---: | :---: |
| **KMU-FED** (6 classes, 1,106 imgs) | 10-Fold CV (`90` epochs, `bs=128`, `lr=0.001`) | **92.68%** *(92.67% ± 6.78% fold mean)* | 97.27% | -4.59% |
| **KDEF** (7 classes, 4,900 imgs) | 1-Fold 80/20 (`400` epochs, `bs=32`, `lr=0.0001`) | **92.24%** | 92.41% | -0.17% |

- **Extension 4 Scope:** The official assignment specifies **KMU-FED** (*"reproduce its performance on the KMU-FED dataset"* and evaluate test-time image quality degradations). KDEF is kept only as a baseline reproduction reference; all Extension 4 degradations are applied on **KMU-FED 10-Fold**.

---

## 2. Extension 4 — Step 2 & Step 3 Results Analysis

### 2.1 Overall Distortion Impact Ranking (10-Fold Mean ± Std)

| Distortion | Clean | S1 (Mild) | S3 (Moderate) | S5 (Severe) | Mean Retention (S1–S5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Reduced Brightness** | `92.67%` | `92.57%` (`-0.1%`) | `87.97%` (`-4.7%`) | `52.54%` (`-40.1%`) | **86.2% (Most Robust)** |
| **Gaussian Blur** | `92.67%` | `90.77%` (`-1.9%`) | `70.62%` (`-22.0%`) | `25.40%` (`-67.3%`) | **67.5% (Moderate)** |
| **Gaussian Noise** | `92.67%` | `30.03%` (`-62.6%`) | `18.45%` (`-74.2%`) | `17.90%` (`-74.8%`) | **22.8% (Catastrophic)** |

### 2.2 Chart-by-Chart Key Takeaways
- **`outputs/extension4/00_degradation_samples.png`:** Visual proof of the 3 controlled test-time degradations across 5 severity levels (`S1–S5`) on a KMU-FED test face.
- **`outputs/extension4/01_severity_curves.png`:** Monotonic degradation curves with tight 10-fold error bands.
  - **Reduced Brightness** holds near baseline through `S3` (`0.40` brightness factor, `94.9%` retention) and only drops substantially at extreme darkness `S4–S5` (`0.25–0.15`).
  - **Gaussian Blur** holds through `S2` (`radius=2.0`, `84.46%`) then degrades steeply at `S4–S5` (`41.66% → 25.40%`).
  - **Gaussian Noise** cliffs immediately at `S1` (`σ=0.03`, `30.03%`) and flattens near random guessing (`16.67%` for 6 classes) by `S3–S5`.
- **`outputs/extension4/02_per_class_f1_heatmap.png`:**
  - **Most resilient emotion:** **Surprise** (`98%` Bright S3, `94%` Blur S3, `66%` Bright S5, `55%` Blur S5) — wide-open eyes and mouth create large, low-frequency geometric cues that survive dimming and blur.
  - **Most vulnerable emotions:** **Disgust** (`81%` clean → `0%` by Noise S3) and **Angry** (`88%` → `61%` Blur S3) — depend on fine, high-frequency eyebrow/nose wrinkles that blur and noise destroy first. **Sadness** drops to `0%` F1 at Blur S5.
- **`outputs/extension4/03_clean_vs_degraded_cm.png`:**
  - Under **Gaussian Noise S5**, the model suffers **complete class collapse**, predicting **`Surprise` for 98%–100% of all faces** (accuracy `17.90%`, Macro F1 `5.08%`).
  - Under **Gaussian Blur S5**, predictions skew heavily toward **`Disgust`** (34%–56% of every class).

### 2.3 Why Did This Happen? (Strong Technical Talking Points for Q&A)
1. **Training-Time Augmentations in ShuffViT-DFER:**
   - The paper's training pipeline (`baseline/combinemodelkmu.py` / `src/train_kmu_baseline.py`) explicitly includes **`ColorJitter(brightness=0.2)`** and **`GaussianBlur(kernel_size=5)`**, **but ZERO Gaussian noise**.
   - Consequently, the model already learned partial invariance to mild/moderate dimming and mild blur, while high-frequency additive pixel noise is completely out-of-distribution for early convolutional filters.
2. **Grayscale NIR vs. Chromatic RGB Noise Discovery:**
   - KMU-FED consists of **grayscale Near-Infrared (NIR)** cabin images (`R = G = B` on every clean pixel).
   - Adding independent 3-channel RGB Gaussian noise injects **colored (R/G/B) speckles** (visible in `00_degradation_samples.png`) that never appear in NIR training data. This out-of-distribution color-channel shift amplifies the already severe noise collapse at `S1 (σ=0.03)`.

### 2.4 How Could ShuffViT-DFER Robustness Be Improved? (Discussion / Future Work)
- **Noise-aware & wider low-light training augmentation:** Add Gaussian noise (`σ ∈ [0.01, 0.08]`), stronger blur, and wider brightness reduction (`0.2–1.0`) during training.
- **Test-time preprocessing for NIR cabin cameras:** Enforce single-channel grayscale luminance (eliminating chromatic sensor noise) + lightweight bilateral/median denoising and CLAHE contrast normalization for dark frames.
- **Confidence-based rejection (abstention):** Flagging unreliable low-confidence predictions in safety-critical driver monitoring systems (evaluated in Step 4).

---

## 3. Extension 4 — Step 4: Prediction Reliability & Confidence Analysis

### 3.1 Key Reliability Numbers (Pooled 10-Fold KMU-FED)

| Condition | Accuracy | Conf (Correct) | Conf (Wrong) | Silent Failures (Wrong & ≥80% Conf) | Flip Rate vs. Clean | Selective Acc (Conf ≥80%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | `92.68%` | `94.81%` | `83.22%` | `4.61%` | `0.00%` | `94.86%` *(89.8% cov)* |
| **Reduced Brightness S3** (`0.40`) | `87.97%` | `92.94%` | `74.40%` | `5.79%` | `9.76%` | `93.07%` *(83.5% cov)* |
| **Reduced Brightness S5** (`0.15`) | `52.53%` | `81.23%` | `64.27%` | `13.20%` | `45.30%` | `71.87%` *(46.9% cov)* |
| **Gaussian Blur S3** (`r=3.0`) | `70.61%` | `89.54%` | `74.39%` | `11.93%` | `26.04%` | `83.03%` *(70.3% cov)* |
| **Gaussian Blur S5** (`r=6.0`) | `25.41%` | `76.70%` | `70.65%` | `26.85%` | `72.69%` | `31.41%` *(39.2% cov)* |
| **Gaussian Noise S1** (`σ=0.03`) | `30.02%` | `79.42%` | `63.27%` | `19.17%` | `67.63%` | `48.04%` *(36.9% cov)* |
| **Gaussian Noise S5** (`σ=0.22`) | `17.90%` | `95.75%` | **`95.96%`** | **`77.12%`** | **`83.00%`** | **`17.74%`** *(93.8% cov)* |

### 3.2 How to Explain the Step 4 Charts to Your Teacher
- **`outputs/extension4/04_confidence_reliability.png`:**
  - *Left plot (Solid = Correct, Dashed = Wrong):* Under **Reduced Brightness** and **Blur**, confidence drops when the model is wrong (healthy separation). Under **Gaussian Noise**, the dashed line spikes to **`95.96%` at S5** — the model becomes **maximally overconfident even while completely wrong**.
  - *Right plot (Silent Failures):* Clean images have only **`4.61%`** confident mistakes, Brightness S5 stays at **`13.20%`**, Blur S5 reaches **`26.85%`**, while **Gaussian Noise S5 explodes to `77.12%`** (nearly 4 out of 5 images silently misclassified).
- **`outputs/extension4/05_flip_rate_and_selective_acc.png`:**
  - *Left plot (Flip Rate):* Noise flips **`67.6%`** of predictions immediately at `S1` and **`83.0%`** at `S5`, whereas Reduced Brightness flips only **`9.8%`** at `S3`.
  - *Right plot (Selective Accuracy @ ≥80% Confidence):* Rejecting low-confidence predictions rescues **Reduced Brightness** (`52.53% → 71.87%` at S5; `87.97% → 93.07%` at S3) and helps **Blur** up to S3 (`70.61% → 83.03%`), but **completely fails for Gaussian Noise** (`17.74%` at S5) because the model is ≥80% confident on `93.8%` of noisy inputs.

---

## 4. Step-by-Step Summary & Final Conclusion (Copy Into Final Notebook Markdown Cell)

- **Step 1 — Baseline Reproduction:** Reimplemented ShuffViT-DFER (`ShuffleNetV2` + `EfficientViT` hybrid `CombinedModel`) on KMU-FED 10-fold CV (**`92.68%`** vs. paper `97.27%`) and KDEF 1-fold 80/20 (**`92.24%`** vs. paper `92.41%`).
- **Step 2 — Controlled Test-Time Degradations:** Kept all 10 trained KMU-FED fold checkpoints strictly frozen and applied 3 distortions × 5 calibrated severity levels (`S1–S5`) exclusively to test images (`17,696` total evaluated test predictions).
- **Step 3 — Clean vs. Degraded Evaluation:** Ranked distortion impact from most to least harmful: **Gaussian Noise** (`22.8%` mean retention; collapses to `17.90%` / `Surprise` class collapse at S5) > **Gaussian Blur** (`67.5%` retention; `25.40%` at S5) > **Reduced Brightness** (`86.2%` retention; `87.97%` through S3, `52.54%` at S5). Per-class F1 showed **Surprise** is most resilient while **Disgust**, **Angry**, and **Sadness** degrade fastest.
- **Step 4 — Prediction Reliability:** Confidence calibration and selective filtering (`≥ 80%`) remain effective under mild/moderate dimming and blur, but fail catastrophically under Gaussian noise (`95.96%` wrong confidence, `77.12%` silent errors, `83.0%` flip rate).

### Final Extension 4 Conclusion
> **ShuffViT-DFER is not uniformly robust to real-world cabin camera degradations.** While its built-in `ColorJitter` and `GaussianBlur` training augmentations provide solid reliability under moderate low-light (`87.97%` at 40% brightness) and mild blur (`90.77%` at `r=1.0`), it suffers **catastrophic accuracy collapse and severe overconfidence under unseen Gaussian noise** (`30.03%` at S1, `17.90%` with `77.12%` silent failures at S5). Before deploying ShuffViT-DFER in safety-critical driver monitoring systems, **noise-aware training augmentation, grayscale NIR luminance enforcement, and lightweight test-time denoising** are essential.

---

## 5. Live Code Review Demo Playbook (Running in Front of Your Teacher)

> **Golden Rule:** Never retrain 10 folds live during a 10–15 minute review! Keep your trained fold checkpoints attached as a Kaggle Input Dataset (or persisted in `/kaggle/working`), and run the **evaluation + plotting cells live** (Boxes 4, 5, 6, 8 take **< 1 minute total** on Kaggle GPU!).

1. **Show the Repository & Clean Structure (1 min):**
   - Point out `baseline/` (pinned upstream reference) vs. `src/` (clean reproducible scripts) vs. `outputs/extension4/` (saved metrics & figures).
2. **Run Box 4 — Baseline vs. Paper Comparison (10 sec):**
   - Shows `01_confusion_matrix.png` side-by-side with the paper's `ok12.png` (`92.68%` vs `97.27%`) and `ok11.png` (`92.24%` vs `92.41%`).
3. **Run Box 5 — Step 2 Live Inference on Frozen 10 Folds (~45 sec on T4):**
   - Proves live that you are **loading the 10 frozen fold checkpoints**, degrading **only test images**, showing `00_degradation_samples.png`, and generating fresh `ext4_kmu_predictions.csv`.
4. **Run Box 6 — Step 3 Metrics, Ranking & Charts (~3 sec):**
   - Generates `01_severity_curves.png`, `02_per_class_f1_heatmap.png`, and `03_clean_vs_degraded_cm.png` live.
5. **Run Box 8 — Step 4 Reliability & Overconfidence (~2 sec):**
   - Generates `04_confidence_reliability.png` and `05_flip_rate_and_selective_acc.png` live, then present the **Final Conclusion**.

---

## 6. Likely Teacher Questions & Crisp Answers (Q&A Cheat Sheet)

1. **"Did you retrain the model on degraded images, or only degrade test images?"**
   - *Answer:* Strictly **test images only**, with all 10 trained baseline checkpoints frozen (`net.eval()`, `torch.no_grad()`), exactly as required to measure out-of-the-box robustness.
2. **"Why is your KMU-FED 10-fold accuracy `92.68%` instead of the paper's `97.27%`?"**
   - *Answer:* Two main differences: (1) our preprocessing uses modern `facenet-pytorch` MTCNN on all `1,106` images (`38` center-crop fallbacks where MTCNN missed extreme faces) vs. the paper's `1,104`-image H5 file, and (2) newer PyTorch/`timm` pretrained weights and deterministic seed splits (`±6.78%` variance across folds). Notably, our KDEF reproduction (`92.24%` vs. `92.41%`) matched the paper within `0.17%`, confirming our `CombinedModel` architecture is faithful.
3. **"Why did you only run Extension 4 on KMU-FED and not KDEF?"**
   - *Answer:* The Extension 4 specification explicitly asks to reproduce and evaluate robustness on **KMU-FED** (real in-cabin driver NIR faces). We still reproduced KDEF as an extra baseline sanity check.
4. **"Why did Gaussian Noise destroy accuracy immediately at S1 while Reduced Brightness barely dropped until S4?"**
   - *Answer:* Two code-verified reasons: (1) the paper's training pipeline already applies `ColorJitter(brightness=0.2)` and `GaussianBlur(kernel_size=5)`, but **zero Gaussian noise**; (2) KMU-FED is grayscale NIR (`R=G=B`), so 3-channel RGB noise injects unseen chromatic speckles that push early convolutional filters completely out-of-distribution.
5. **"Why does the model become 96% confident on WRONG predictions under Noise S5?"**
   - *Answer:* Standard cross-entropy neural networks are poorly calibrated on out-of-distribution inputs — heavy noise pushes feature maps into a single region of logit space (`Surprise` for 98–100% of images) with large logit magnitudes, producing high softmax probabilities even though accuracy is random (`17.90%`).
6. **"Which emotions are hardest to recognize under degradation and why?"**
   - *Answer:* **Disgust**, **Angry**, and **Sadness** degrade fastest because they rely on subtle, high-frequency local features (eyebrow furrowing, nose wrinkles), whereas **Surprise** stays strongest because wide-open eyes and mouth are large low-frequency geometric cues.
7. **"What is the ShuffViT-DFER architecture actually doing?"**
   - *Answer:* `CombinedModel` (`baseline/models/combmodel1.py`) fuses a lightweight CNN (**ShuffleNetV2** for fast local spatial features) with a lightweight Vision Transformer (**EfficientViT** for global facial context) before a linear classification head.
8. **"How would you fix this robustness gap in a real driver-monitoring system?"**
   - *Answer:* Add noise + strong low-light augmentations during training, enforce single-channel grayscale luminance + lightweight denoising/CLAHE at inference time, and apply temperature scaling / OOD detection before confidence-based abstention.

