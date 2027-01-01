import base64
import io
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

# Suppress noisy TensorFlow startup logs before importing TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dataset import IMG_SIZE, preprocess_single_image

MODEL_PATH = APP_DIR / "best_tb_model_256.keras"
OUTPUTS_DIR = APP_DIR / "outputs"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

MODES = {
    "screening": {
        "label": "Screening (default)",
        "threshold": 0.1739,
        "summary": "Val-tuned for >=95% TB recall | Test Acc: 95.24% · Sens: 92.38% · Spec: 98.10% (AUC 0.9916)",
    },
    "balanced": {
        "label": "Balanced (Youden)",
        "threshold": 0.1739,
        "summary": "Val-tuned Youden's J | Test Acc: 95.24% · Sens: 92.38% · Spec: 98.10% (AUC 0.9916)",
    },
}

TEST_METRICS = [
    {
        "operating_point": "Default cutoff",
        "threshold": 0.5000,
        "accuracy": "86.67%",
        "sensitivity": "73.33%",
        "specificity": "100.00%",
        "f1": "0.8462",
        "fp_fn": "0 / 28",
        "highlight": False,
    },
    {
        "operating_point": "Youden (Balanced)",
        "threshold": 0.1739,
        "accuracy": "95.24%",
        "sensitivity": "92.38%",
        "specificity": "98.10%",
        "f1": "0.9510",
        "fp_fn": "2 / 8",
        "highlight": False,
    },
    {
        "operating_point": "Screening (>=95% val recall)",
        "threshold": 0.1739,
        "accuracy": "95.24%",
        "sensitivity": "92.38%",
        "specificity": "98.10%",
        "f1": "0.9510",
        "fp_fn": "2 / 8",
        "highlight": True,
    },
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

_model_lock = threading.Lock()
_model = None
_gradcam_components = None


def _output_ndim(layer):
    shape = getattr(layer, "output_shape", None)
    if isinstance(shape, tuple):
        return len(shape)
    try:
        return len(layer.output.shape)
    except Exception:
        return None


def _build_gradcam_components(model):
    """Find the last 4D conv layer inside a nested backbone (e.g., DenseNet-121) or flat model."""
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                if _output_ndim(sub) == 4:
                    extractor = tf.keras.Model(
                        layer.inputs,
                        [layer.get_layer(sub.name).output, layer.output],
                    )
                    return idx, extractor, None

    for layer in reversed(model.layers):
        if _output_ndim(layer) == 4:
            grad_model = tf.keras.Model(
                model.inputs,
                [layer.output, model.output],
            )
            return None, None, grad_model

    raise ValueError("No 4D convolutional layer found for Grad-CAM.")


def get_model_and_gradcam():
    global _model, _gradcam_components
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        _model = tf.keras.models.load_model(str(MODEL_PATH))
        try:
            _gradcam_components = _build_gradcam_components(_model)
        except Exception:
            _gradcam_components = None
    return _model, _gradcam_components


def compute_gradcam(model, components, model_input: np.ndarray, disp_img: np.ndarray, alpha: float = 0.40):
    if components is None:
        raise RuntimeError("Grad-CAM components unavailable for this model.")

    backbone_idx, extractor, grad_model = components
    x_in = tf.cast(model_input, tf.float32)

    with tf.GradientTape() as tape:
        if extractor is not None:
            x = x_in
            for layer in model.layers[:backbone_idx]:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)
            conv_outputs, x = extractor(x, training=False)
            tape.watch(conv_outputs)
            for layer in model.layers[backbone_idx + 1 :]:
                x = layer(x, training=False)
            preds = x
        else:
            conv_outputs, preds = grad_model(x_in, training=False)
            tape.watch(conv_outputs)
        target = tf.reshape(preds, (-1,))[0]

    grads = tape.gradient(target, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradients returned None for the selected convolutional layer.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = (
        (heatmap / max_val).numpy()
        if float(max_val) > 0
        else np.zeros(heatmap.shape, dtype=np.float32)
    )

    base = np.asarray(disp_img, dtype=np.float32)
    if base.ndim == 2:
        base = np.stack([base, base, base], axis=-1)
    if base.max() > 1.5:
        base = base / 255.0
    base = np.clip(base, 0.0, 1.0)

    h, w = base.shape[:2]
    hm_resized = Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)).resize(
        (w, h), Image.BILINEAR
    )
    hm_norm = np.asarray(hm_resized, dtype=np.float32) / 255.0
    colored = matplotlib.colormaps["jet"](hm_norm)[..., :3]

    overlay = np.clip((1.0 - alpha) * base + alpha * colored, 0.0, 1.0)
    return (base * 255).astype(np.uint8), (overlay * 255).astype(np.uint8)


def _array_to_data_url(arr: np.ndarray) -> str:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _bytes_to_png_data_url(raw_bytes: bytes) -> str:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        # Cap oversized preview images for snappy browser display while preserving aspect ratio
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def _discover_output_plots() -> list[dict]:
    if not OUTPUTS_DIR.is_dir():
        return []

    definitions = [
        ("training", "training_curves", "Training Curves", "Train vs. validation Loss, Accuracy, and ROC-AUC across Stages 1 and 2."),
        ("evaluation", "evaluation_plots", "Evaluation Plots", "Held-out test confusion matrix (threshold 0.50) and ROC curve (AUC = 0.9916)."),
        ("gradcam", "gradcam", "Grad-CAM Audit", "Sample attention overlays on Normal and TB test scans after shortcut cleanup."),
    ]
    png_files = sorted(p.name for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    plots = []
    for plot_id, keyword, title, caption in definitions:
        match = next((name for name in png_files if keyword in name.lower()), None)
        if match:
            plots.append(
                {
                    "id": plot_id,
                    "title": title,
                    "caption": caption,
                    "url": f"/outputs/{match}",
                }
            )
    return plots


@app.route("/")
def index():
    return send_from_directory(APP_DIR, "index.html")


@app.route("/styles.css")
def styles():
    return send_from_directory(APP_DIR, "styles.css")


@app.route("/script.js")
def script():
    return send_from_directory(APP_DIR, "script.js")


@app.route("/outputs/<path:filename>")
def output_image(filename: str):
    if Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        return jsonify({"error": "File type not allowed."}), 404
    return send_from_directory(OUTPUTS_DIR, filename)


@app.route("/api/config", methods=["GET"])
def api_config():
    return jsonify(
        {
            "model_ready": MODEL_PATH.exists(),
            "model_name": "DenseNet-121",
            "img_size": IMG_SIZE,
            "roc_auc": "0.9916",
            "test_split": "105 Normal / 105 TB",
            "modes": MODES,
            "metrics": TEST_METRICS,
            "plots": _discover_output_plots(),
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "file" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    uploaded = request.files["file"]
    if not uploaded.filename:
        return jsonify({"error": "Please select an image file."}), 400

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Upload a PNG, JPG, or JPEG X-ray."}), 400

    mode_key = request.form.get("mode", "screening")
    if mode_key not in MODES:
        mode_key = "screening"
    mode_cfg = MODES[mode_key]
    threshold = float(mode_cfg["threshold"])

    raw_bytes = uploaded.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    try:
        with Image.open(io.BytesIO(raw_bytes)) as check_img:
            check_img.verify()
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Could not read image. Please upload a valid PNG or JPG file."}), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        t0 = time.perf_counter()
        disp_img, model_img = preprocess_single_image(str(tmp_path), IMG_SIZE)
        x = np.asarray(model_img, dtype=np.float32)
        if x.ndim == 3:
            x = np.expand_dims(x, axis=0)

        with _model_lock:
            model, components = get_model_and_gradcam()
            prob_tb = float(model.predict(x, verbose=0).ravel()[0])

            gradcam_error = None
            gradcam_url = None
            clean_arr = np.asarray(disp_img, dtype=np.uint8)
            try:
                clean_arr, overlay_arr = compute_gradcam(model, components, x, disp_img)
                gradcam_url = _array_to_data_url(overlay_arr)
            except Exception as exc:
                gradcam_error = str(exc)

        elapsed_ms = round((time.perf_counter() - t0) * 1000)

        return jsonify(
            {
                "probability": round(prob_tb, 6),
                "threshold": threshold,
                "mode": mode_key,
                "mode_label": mode_cfg["label"],
                "summary": mode_cfg["summary"],
                "classification": "TB Flagged" if prob_tb >= threshold else "Normal",
                "is_tb": prob_tb >= threshold,
                "inference_ms": elapsed_ms,
                "filename": uploaded.filename,
                "original_image": _bytes_to_png_data_url(raw_bytes),
                "preprocessed_image": _array_to_data_url(clean_arr),
                "gradcam_image": gradcam_url,
                "gradcam_error": gradcam_error,
            }
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"error": "File is too large. Maximum size is 16 MB."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting TB Chest X-Ray Screening server at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
