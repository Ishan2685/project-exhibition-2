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

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

_model_lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        _model = tf.keras.models.load_model(str(MODEL_PATH))
    return _model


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
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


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
            "modes": MODES,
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
            model = get_model()
            prob_tb = float(model.predict(x, verbose=0).ravel()[0])

        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        clean_arr = np.asarray(disp_img, dtype=np.uint8)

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
