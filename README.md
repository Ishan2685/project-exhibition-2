# Tuberculosis Detection from Chest X-Rays (DenseNet-121)

End-to-end chest X-ray screening project built with TensorFlow/Keras, Flask, and an HTML/CSS/JS web interface, focused on **eliminating dataset shortcut learning** to report honest evaluation metrics.

> **Disclaimer:** Educational and research demo only — not a medical device or clinical diagnosis.

## Project Structure
- `dataset.py` — Exact MD5 deduplication, grayscale decoding, fixed border crop (`top=0.08, bottom=0.88, left=0.10, right=0.90`), per-image z-score contrast normalization, and class balancing.
- `model.py` — Pretrained DenseNet-121 backbone with 2-phase training (frozen warm-up + fine-tuning).
- `train.py` — Training loop, evaluation metrics, ROC/confusion-matrix plotting, and Grad-CAM generation.
- `app.py` — Flask backend API serving the web UI, `dataset.py` preprocessing, model inference, and Grad-CAM generation.
- `index.html`, `styles.css`, `script.js` — Standalone HTML/CSS/JS web frontend wired to `/api/config` and `/api/predict` with validation-tuned thresholds and interactive cutoff exploration.
- `best_tb_model_256.keras` — Final trained model (~38 MB).

## Shortcut Cleanup Audit
Before cleanup, the raw Kaggle dataset produced inflated accuracy (**99.37%**) driven by non-lung shortcuts (border/contrast differences, corner markers, redaction boxes, and letterbox padding).

Cleanup steps:
1. Exact MD5 duplicate removal (`0` Normal, `3` TB removed initially).
2. Flat-border / letterbox padding quarantine (`34` Normal, `28` TB flagged).
3. Cropped dHash (Hamming threshold `6`) near-duplicate pruning.
4. Grayscale decoding, fixed border cropping, per-image z-score normalization, and 50/50 class balancing.

**Final cleaned dataset:** `3,500` unique Normal and `697` unique TB scans, balanced to `697` per class (`1,394` total) -> **975 Train / 209 Val / 210 Test** (`105` Normal, `105` TB).

## Held-Out Test Results (105 Normal / 105 TB)
Thresholds were tuned strictly on the **validation set** (never the test set).

| Operating Point | Threshold | Accuracy | Sensitivity (TB Recall) | Specificity (Normal Recall) | TB F1 | FP / FN |
|---|---:|---:|---:|---:|---:|---|
| Default cutoff | `0.5000` | 86.67% | 73.33% | 100.00% | 0.8462 | 0 / 28 |
| Youden (Balanced) | `0.1739` | 95.24% | 92.38% | 98.10% | 0.9510 | 2 / 8 |
| **Screening (>=95% val recall, app default)** | **`0.1739`** | **95.24%** | **92.38%** | **98.10%** | **0.9510** | **2 / 8** |
**Test ROC-AUC:** `0.9916`

## Results & Visuals
![Training Curves](outputs/Copy%20of%20training_curves.png)
![Evaluation Plots](outputs/Copy%20of%20evaluation_plots.png)
![Grad-CAM After Cleanup](outputs/Copy%20of%20gradcam_after_cleanup.png)

## Notes & Limitations
- **Grad-CAM** is used solely as a coarse shortcut-debugging visual, not clinical localization (DenseNet-121's final feature map is heavily downsampled and lacks radiologist lesion-mask validation).
- Single-dataset evaluation; external cross-hospital validation (e.g., Shenzhen or Montgomery County) is planned future work.

## Run Locally
```bash
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.
