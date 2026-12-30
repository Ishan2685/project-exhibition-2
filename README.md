# Tuberculosis Detection from Chest X-Rays (DenseNet-121)

End-to-end chest X-ray screening project built with TensorFlow/Keras and Streamlit, focused on **eliminating dataset shortcut learning** to report honest evaluation metrics.

> **Disclaimer:** Educational and research demo only — not a medical device or clinical diagnosis.

## Project Structure
- `dataset.py` — Exact MD5 deduplication, grayscale decoding, fixed border crop (`top=0.08, bottom=0.88, left=0.10, right=0.90`), per-image z-score contrast normalization, and class balancing.
- `model.py` — Pretrained DenseNet-121 backbone with 2-phase training (frozen warm-up + fine-tuning).
- `train.py` — Training loop, evaluation metrics, ROC/confusion-matrix plotting, and Grad-CAM generation.
- `app.py` — Streamlit web app wired to `dataset.py` preprocessing and validation-tuned thresholds.
- `best_tb_model.keras` — Final trained model (~38 MB).

## Shortcut Cleanup Audit
Before cleanup, the raw Kaggle dataset produced inflated accuracy (**99.37%**) driven by non-lung shortcuts (border/contrast differences, corner markers, redaction boxes, and letterbox padding).

Cleanup steps:
1. Exact MD5 duplicate removal (`0` Normal, `3` TB removed initially).
2. Flat-border / letterbox padding quarantine (`34` Normal, `28` TB flagged).
3. Cropped dHash (Hamming threshold `6`) near-duplicate pruning.
4. Grayscale decoding, fixed border cropping, per-image z-score normalization, and 50/50 class balancing.

**Final cleaned dataset:** `1,898` unique Normal and `534` unique TB scans, balanced to `534` per class (`1,068` total) -> **747 Train / 160 Val / 161 Test** (`81` Normal, `80` TB).

## Held-Out Test Results (81 Normal / 80 TB)
Thresholds were tuned strictly on the **validation set** (never the test set).

| Operating Point | Threshold | Accuracy | Sensitivity (TB Recall) | Specificity (Normal Recall) | TB F1 | FP / FN |
|---|---:|---:|---:|---:|---:|---|
| Default cutoff | `0.5000` | 83.23% | 66.25% | 100.00% | 0.7970 | 0 / 27 |
| Lowered cutoff | `0.4000` | 84.47% | 70.00% | 98.77% | 0.8175 | 1 / 24 |
| Youden (Balanced) | `0.2275` | 89.44% | 83.75% | 95.06% | 0.8874 | 4 / 13 |
| **Screening (>=95% val recall, app default)** | **`0.1255`** | **90.06%** | **88.75%** | **91.36%** | **0.8987** | **7 / 9** |

**Test ROC-AUC:** `0.9676`

## Results & Visuals
![Training Curves](outputs/training_curves.png)
![Evaluation Plots](outputs/evaluation_plots.png)
![Grad-CAM After Cleanup](outputs/gradcam_after_cleanup.png)

## Notes & Limitations
- **Grad-CAM** is used solely as a coarse shortcut-debugging visual, not clinical localization (DenseNet-121's final feature map is heavily downsampled and lacks radiologist lesion-mask validation).
- Single-dataset evaluation; external cross-hospital validation (e.g., Shenzhen or Montgomery County) is planned future work.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
