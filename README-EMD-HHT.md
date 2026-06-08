# EEG Digit Classification — Short README (for discussion)

## Why this repo?

I implement a **paper-aligned EEG pipeline** and a **1D-CNN baseline** for digit classification. The goal is to follow the paper’s steps as closely as practical and make each stage auditable and swappable.

---

## Data & Assumptions

* Device: **EMOTIV EPOC+**, **fs = 128 Hz**, **14 channels**.
* Trial window: **2 s → 256 samples** per channel.
* Labels: digits **0–9** (balanced selection during experiments).

---

## Pipeline (paper-aligned), step-by-step

1. **Segmentation & Length Fix**

   * Each event → 14×T array.
   * **Resample to 256** samples with `resample_poly`.

2. **Train/Test Split (event-level)**

   * Prevents information leakage in later steps.

3. **Channel-wise Normalization (raw)**

   * **z-score per channel**, statistics computed **only on train**.

4. **Denoising (before banding)**

   * **50 Hz notch** (or local mains)
   * **Low-pass 45 Hz**, Butterworth **order=5**.

5. **Six Sub-bands (Butterworth, order=5)**

   * **delta** (0.5–4), **theta** (4–8), **alpha** (8–12),
     **beta\_low** (12–16), **beta\_high** (16–24), **gamma** (24–40).

6. **Feature Extraction (two tracks)**

   * **Hilbert-only (fast baseline):** on each band signal →
     **IA** (amplitude envelope), **IP**, **IF**.
   * **EMD + HHT (paper’s core):** decompose band signal into **IMFs**, then Hilbert on each IMF → **IA/IP/IF per IMF**.

     * Practical setting: **n\_imfs = 3–5** first, then scale.

7. **Feature Packaging**

   * Save per band to Drive with `np.savez_compressed`:
     `IA`, `IF`, `y` (and optionally `event_ids`).


8. **Model Input Standardization**

   * Before the CNN, **z-score** features **per input channel** using **train** stats (IA often benefits from `log1p` first; IF is centered/scaled by band).

---

## Model (classification)

* **Baseline:** compact **1D-CNN** (Conv-BN-ReLU blocks + GlobalAvgPool + Linear).
* **Input shape:** `(N, C_in, 256)`, where `C_in = 14 × n_imfs × #bands × #features(IA/IF)`.
* Fusion options:

  * **Early fusion:** concat bands/features along channel axis (simple & fast).
  * **Late fusion:** train per band, average logits (interpretable).

**Training tips**

* Optimizer: AdamW; LR≈`1e-3 → 3e-4`, weight decay≈`1e-3–5e-3`.
* Regularization: dropout `0.2–0.3`, label smoothing `0.05`.
* Early stopping on **validation** loss; **test** only once at the end.

---

## Results & Diagnostics

* Track **accuracy** and **macro-F1** on val/test.
* Use **confusion matrix** + **per-class precision/recall/F1** to see which digits confound.

---

## Colab / Compute Notes

* **EMD is CPU-bound.** Use **Colab Pro – CPU High-RAM** for EMD steps.
* Start with **delta → theta → alpha**, **n\_imfs=3–5**, **limited samples**, then scale up.
* Save each band immediately (`np.savez_compressed`) to manage RAM.

---

## How to (very short)

```python
# Load multiple bands and early-fuse IA (and IF if desired)
X_train, y_train = early_fuse_safe(train_paths, bands=BANDS, use_feats=("IA","IF"))
X_test,  y_test  = early_fuse_safe(test_paths,  bands=BANDS, use_feats=("IA","IF"))

# Standardize by train stats (per input channel)
mean = X_train.mean(axis=(0,2), keepdims=True); std = X_train.std(axis=(0,2), keepdims=True)
X_train = (X_train - mean) / np.where(std==0, 1, std)
X_test  = (X_test  - mean) / np.where(std==0, 1, std)

# 1D-CNN → train → early stop → test
```



*This README is intentionally concise for an academic briefing; the notebook includes executable cells and comments for each step.*
