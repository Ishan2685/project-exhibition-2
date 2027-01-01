import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dataset import IMG_SIZE, preprocess_single_image

MODEL_PATH = APP_DIR / "best_tb_model_256.keras"

MODES = {
    "Screening (default)": {
        "threshold": 0.1739,
        "summary": "Val-tuned for >=95% TB recall | Test Acc: 95.24% · Sens: 92.38% · Spec: 98.10% (AUC 0.9916)",
    },
    "Balanced (Youden)": {
        "threshold": 0.1739,
        "summary": "Val-tuned Youden's J | Test Acc: 95.24% · Sens: 92.38% · Spec: 98.10% (AUC 0.9916)",
    },
}

st.set_page_config(page_title="TB Chest X-Ray Screening Demo", layout="wide")


@st.cache_resource
def load_tb_model():
    return tf.keras.models.load_model(str(MODEL_PATH))


def _output_ndim(layer):
    shape = getattr(layer, "output_shape", None)
    if isinstance(shape, tuple):
        return len(shape)
    try:
        return len(layer.output.shape)
    except Exception:
        return None


@st.cache_resource
def build_gradcam_components(_model):
    """Find the last 4D conv layer inside a nested backbone (e.g., DenseNet-121) or flat model."""
    for idx, layer in enumerate(_model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                if _output_ndim(sub) == 4:
                    extractor = tf.keras.Model(
                        layer.inputs,
                        [layer.get_layer(sub.name).output, layer.output],
                    )
                    return idx, extractor, None

    for layer in reversed(_model.layers):
        if _output_ndim(layer) == 4:
            grad_model = tf.keras.Model(
                _model.inputs,
                [layer.output, _model.output],
            )
            return None, None, grad_model

    raise ValueError("No 4D convolutional layer found for Grad-CAM.")


def make_gradcam_overlay(model, model_input: np.ndarray, disp_img: np.ndarray, alpha: float = 0.40):
    backbone_idx, extractor, grad_model = build_gradcam_components(model)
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
            for layer in model.layers[backbone_idx + 1:]:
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
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = (heatmap / max_val).numpy() if float(max_val) > 0 else np.zeros(heatmap.shape, dtype=np.float32)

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


st.title("Tuberculosis Chest X-Ray Screening (DenseNet-121)")
st.warning(
    "Educational/research demo only — not a medical diagnosis. "
    "Always consult a qualified clinician for clinical decisions."
)

if not MODEL_PATH.exists():
    st.error(f"Model file not found at `{MODEL_PATH}`.")
    st.stop()

with st.sidebar:
    st.header("Operating Threshold")
    mode_name = st.radio("Decision mode", list(MODES.keys()), index=0)
    threshold = MODES[mode_name]["threshold"]
    st.caption(MODES[mode_name]["summary"])
    st.markdown("---")
    st.caption(
        "Thresholds were tuned on the held-out validation set (never the test set) "
        "after duplicate, letterbox/padding, border-crop, grayscale, and contrast cleanup."
    )

uploaded = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    model = load_tb_model()
    suffix = Path(uploaded.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    try:
        disp_img, model_img = preprocess_single_image(tmp_path, IMG_SIZE)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    x = np.asarray(model_img, dtype=np.float32)
    if x.ndim == 3:
        x = np.expand_dims(x, axis=0)

    prob_tb = float(model.predict(x, verbose=0).ravel()[0])
    is_tb = prob_tb >= threshold

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Predicted p(TB)", f"{prob_tb:.4f}")
    col_m2.metric("Active Threshold", f"{threshold:.4f}")
    col_m3.metric("Classification", "TB Flagged" if is_tb else "Normal")

    if is_tb:
        st.error(
            f"**Flagged for Tuberculosis review** — p(TB) = `{prob_tb:.4f}` is at or above "
            f"the `{mode_name}` threshold (`{threshold:.4f}`)."
        )
    else:
        st.success(
            f"**Normal (below threshold)** — p(TB) = `{prob_tb:.4f}` is below "
            f"the `{mode_name}` threshold (`{threshold:.4f}`)."
        )

    st.progress(min(max(prob_tb, 0.0), 1.0))

    col_img1, col_img2, col_img3 = st.columns(3)
    with col_img1:
        st.image(Image.open(uploaded), caption="Original Uploaded X-Ray")

    try:
        clean_img, gradcam_img = make_gradcam_overlay(model, x, disp_img)
        with col_img2:
            st.image(clean_img, caption="Preprocessed Input (Cropped & Grayscale)")
        with col_img3:
            st.image(gradcam_img, caption="Grad-CAM Attention Overlay")
    except Exception as exc:
        st.info(f"Preprocessed preview shown below; Grad-CAM overlay could not be computed: {exc}")
        base = np.asarray(disp_img, dtype=np.float32)
        if base.max() > 1.5:
            base = base / 255.0
        with col_img2:
            st.image(np.clip(base, 0.0, 1.0), caption="Preprocessed Input (Cropped & Grayscale)")
