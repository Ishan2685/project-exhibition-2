%%writefile model.py
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121


def build_tb_model(
    img_size: int = 224,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
):
    """Build a DenseNet-121 binary classifier for TB detection."""
    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    for layer in base_model.layers:
      layer.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tb_probability")(x)

    model = models.Model(inputs=base_model.input, outputs=outputs, name="tb_densenet121")
    _compile_model(model, learning_rate)
    return model, base_model


def _compile_model(model: tf.keras.Model, learning_rate: float):
    """Compile the model with clinical binary classification metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )


def unfreeze_for_finetuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    unfreeze_last_n_layers: int = 60,
    learning_rate: float = 1e-5,
):
    """Unfreeze the top convolutional layers while keeping BatchNorm layers frozen."""
    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - unfreeze_last_n_layers)

    for idx, layer in enumerate(base_model.layers):
        if idx < cutoff or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    _compile_model(model, learning_rate)
    return model


def find_last_spatial_layer(model: tf.keras.Model) -> str:
    """Find the final 4D spatial feature map layer (e.g., DenseNet-121's final ReLU)."""
    for layer in reversed(model.layers):
        try:
            output_shape = layer.output.shape
            if output_shape is not None and len(output_shape) == 4:
                return layer.name
        except AttributeError:
            continue
    raise ValueError("No 4D spatial layer found in the model for Grad-CAM.")


def make_gradcam_heatmap(
    img_array: tf.Tensor,
    model: tf.keras.Model,
    last_conv_layer_name: str | None = None,
) -> np.ndarray:
    """Compute a normalized 2D Grad-CAM heatmap for the Tuberculosis class."""
    if last_conv_layer_name is None:
        last_conv_layer_name = find_last_spatial_layer(model)

    grad_model = models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        tape.watch(img_array)
        conv_outputs, predictions = grad_model(img_array, training=False)
        tb_score = predictions[:, 0]

    grads = tape.gradient(tb_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def overlay_gradcam(
    display_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.40,
) -> np.ndarray:
    """Blend a Grad-CAM heatmap onto an RGB uint8 X-ray image using Matplotlib's jet colormap."""
    h, w = display_img.shape[:2]
    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], [h, w]).numpy().squeeze()

    colormap = plt.get_cmap("jet")
    colored_heatmap = (colormap(heatmap_resized)[:, :, :3] * 255).astype(np.float32)

    blended = (1.0 - alpha) * display_img.astype(np.float32) + alpha * colored_heatmap
    return np.clip(blended, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    model, base_model = build_tb_model(img_size=224)
    print(f"Model built: {model.name}")
    print(f"Total params: {model.count_params():,}")
    print(f"Grad-CAM target layer: {find_last_spatial_layer(model)}")

    dummy_input = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
    heatmap = make_gradcam_heatmap(dummy_input, model)
    print(f"Grad-CAM test passed! Heatmap shape: {heatmap.shape}")