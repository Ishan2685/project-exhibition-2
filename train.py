import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121

from dataset import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMG_SIZE,
    RAW_DATASET_PATH,
    SEED,
    get_datasets,
    preprocess_single_image,
)

PROJECT_DIR = Path("/content/drive/MyDrive/tb_detection")
MODEL_SAVE_PATH = PROJECT_DIR / "best_tb_model_256.keras"
STAGE2_TEMP_PATH = Path("/content/stage2_best.keras")
OUTPUT_DIR = PROJECT_DIR / "outputs"

BALANCE_CLASSES = True  # True = exact 50/50 split; False = all 4,197 images with class weights
STAGE1_EPOCHS = 8
STAGE2_EPOCHS = 10
SCREENING_THRESHOLD = 0.40


def set_seeds(seed: int = SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compile_model(model: tf.keras.Model, learning_rate: float):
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


def build_densenet(img_size: int = IMG_SIZE, dropout_rate: float = 0.3):
    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    base_model.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(base_model.output)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tb_probability")(x)

    model = models.Model(inputs=base_model.input, outputs=outputs, name="tb_densenet121")
    compile_model(model, learning_rate=1e-3)
    return model, base_model


def unfreeze_top_layers(model, base_model, unfreeze_last_n: int = 60, lr: float = 1e-5):
    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - unfreeze_last_n)
    for idx, layer in enumerate(base_model.layers):
        if idx < cutoff or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
    compile_model(model, learning_rate=lr)
    return model


def find_last_spatial_layer(model: tf.keras.Model) -> str:
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except (AttributeError, ValueError):
            continue
    raise ValueError("No 4D spatial layer found for Grad-CAM.")


def make_gradcam_heatmap(img_tensor: tf.Tensor, model: tf.keras.Model) -> np.ndarray:
    last_conv = find_last_spatial_layer(model)
    grad_model = models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv).output, model.output],
    )
    with tf.GradientTape() as tape:
        tape.watch(img_tensor) 
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        tb_score = predictions[:, 0]

    grads = tape.gradient(tb_score, conv_outputs)
    if grads is None:
        return np.zeros((7, 7), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0.0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def overlay_gradcam(display_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.40):
    h, w = display_img.shape[:2]
    hm_resized = tf.image.resize(heatmap[..., np.newaxis], [h, w]).numpy().squeeze()
    colored = (plt.get_cmap("jet")(hm_resized)[:, :, :3] * 255).astype(np.float32)
    blended = (1.0 - alpha) * display_img.astype(np.float32) + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_training_curves(hist1, hist2, save_path: Path):
    def join(key):
        return hist1.history[key] + hist2.history[key]

    stage1_len = len(hist1.history["loss"])
    epochs = range(1, stage1_len + len(hist2.history["loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, title in zip(
        axes,
        ["loss", "accuracy", "auc"],
        ["Loss (Check Overfitting)", "Accuracy", "ROC-AUC"],
    ):
        ax.plot(epochs, join(key), label=f"Train {key}")
        ax.plot(epochs, join(f"val_{key}"), label=f"Val {key}")
        ax.axvline(stage1_len, color="gray", linestyle="--", label="Stage 2 Start")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_and_plot(model, test_ds, y_test: np.ndarray, save_path: Path):
    y_probs = model.predict(test_ds, verbose=1).ravel()
    auc_score = roc_auc_score(y_test, y_probs)

    for thresh in (0.50, SCREENING_THRESHOLD):
        y_pred = (y_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        print(f"\n--- Test Metrics (Threshold = {thresh:.2f}) ---")
        print(f"ROC-AUC:     {auc_score:.4f}")
        print(f"Sensitivity: {sens:.4f} (TB Recall)")
        print(f"Specificity: {spec:.4f} (Normal Recall)")
        print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

    y_pred_default = (y_probs >= 0.50).astype(int)
    cm = confusion_matrix(y_test, y_pred_default, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_probs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("Test Confusion Matrix (Threshold = 0.50)")
    axes[0].set_xticks([0, 1], CLASS_NAMES)
    axes[0].set_yticks([0, 1], CLASS_NAMES)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            axes[0].text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=12, fontweight="bold",
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    axes[1].plot(fpr, tpr, lw=2, label=f"DenseNet-121 (AUC = {auc_score:.4f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set_title("Test ROC Curve (After Cleanup)")
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_gradcam_grid(model, split_info: dict, save_path: Path):
    normal_idx = np.where(split_info["y_test"] == 0)[0][:4]
    tb_idx = np.where(split_info["y_test"] == 1)[0][:4]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for row, (indices, name) in enumerate([(normal_idx, "Normal"), (tb_idx, "TB")]):
        for col, idx in enumerate(indices):
            img_path = split_info["test_paths"][idx]
            disp_img, model_input = preprocess_single_image(img_path, IMG_SIZE)
            prob = float(model.predict(model_input, verbose=0)[0, 0])
            hm = make_gradcam_heatmap(model_input, model)
            overlay = overlay_gradcam(disp_img, hm)
            axes[row, col].imshow(overlay)
            axes[row, col].set_title(f"{name} | p(TB)={prob:.2f}")
            axes[row, col].axis("off")

    plt.suptitle("Grad-CAM Check After Shortcut Cleanup (Held-Out Test Set)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    set_seeds(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, split_info = get_datasets(
        raw_path=RAW_DATASET_PATH,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        balance_classes=BALANCE_CLASSES,
        seed=SEED,
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=split_info["y_train"],
    )
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    print(f"Class weights -> Normal: {class_weight[0]:.2f}, TB: {class_weight[1]:.2f}")

    model, base_model = build_densenet(IMG_SIZE)

    print("\n=== Stage 1: Training Classifier Head (Frozen Backbone) ===")
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(MODEL_SAVE_PATH),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=3, restore_best_weights=True
            ),
        ],
    )
    best_p1_loss = min(hist1.history["val_loss"])

    print("\n=== Stage 2: Fine-Tuning Top DenseNet Layers ===")
    model = unfreeze_top_layers(model, base_model, unfreeze_last_n=60, lr=1e-5)
    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(STAGE2_TEMP_PATH),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=4, restore_best_weights=True
            ),
        ],
    )
    best_p2_loss = min(hist2.history["val_loss"])

    if STAGE2_TEMP_PATH.exists() and best_p2_loss <= best_p1_loss:
        shutil.copy2(STAGE2_TEMP_PATH, MODEL_SAVE_PATH)
        print(f"Stage 2 improved val_loss ({best_p1_loss:.4f} -> {best_p2_loss:.4f}). Saved.")
    else:
        print(f"Stage 1 had better val_loss ({best_p1_loss:.4f} vs {best_p2_loss:.4f}). Kept Stage 1.")

    if STAGE2_TEMP_PATH.exists():
        STAGE2_TEMP_PATH.unlink()

    save_training_curves(hist1, hist2, OUTPUT_DIR / "training_curves.png")

    print(f"\nEvaluating best model: {MODEL_SAVE_PATH}")
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    evaluate_and_plot(best_model, test_ds, split_info["y_test"], OUTPUT_DIR / "evaluation_plots.png")
    save_gradcam_grid(best_model, split_info, OUTPUT_DIR / "gradcam_after_cleanup.png")
    print(f"\nDone! Saved model to {MODEL_SAVE_PATH} and plots to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
