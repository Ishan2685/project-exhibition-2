import hashlib
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.densenet import preprocess_input

RAW_DATASET_PATH = "/content/drive/MyDrive/tb_detection/dataset.zip"
IMG_SIZE = 256
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ["Normal", "Tuberculosis"]
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Exact margins you verified in your preview plot
CROP_TOP = 0.08
CROP_BOTTOM = 0.88
CROP_LEFT = 0.10
CROP_RIGHT = 0.90


def _find_class_root(search_dir: Path) -> Path:
    candidates = [search_dir] + [p for p in search_dir.rglob("*") if p.is_dir()]
    for folder in candidates:
        subfolders = {sub.name.lower(): sub for sub in folder.iterdir() if sub.is_dir()}
        if "normal" in subfolders and "tuberculosis" in subfolders:
            return folder
    raise FileNotFoundError(
        f"Could not find 'Normal' and 'Tuberculosis' folders inside: {search_dir}"
    )


def resolve_dataset_dir(raw_path: str = RAW_DATASET_PATH) -> Path:
    path = Path(raw_path)
    if path.is_dir():
        return _find_class_root(path)

    zip_path = next(
        (c for c in [path] + list(path.parents) if c.is_file() and c.suffix.lower() == ".zip"),
        None,
    )
    if zip_path is None:
        raise FileNotFoundError(f"Dataset path not found: {raw_path}")

    extract_dir = (
        Path("/content/dataset_extracted")
        if Path("/content").is_dir()
        else zip_path.parent / f"{zip_path.stem}_extracted"
    )
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        print(f"Extracting {zip_path} to {extract_dir} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("Extraction complete.")

    return _find_class_root(extract_dir)


def _deduplicate_paths(paths: list[str]) -> tuple[list[str], int]:
    """Remove exact MD5 duplicate files before balancing and splitting."""
    seen = set()
    unique = []
    for p in paths:
        digest = hashlib.md5(Path(p).read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(p)
    return unique, len(paths) - len(unique)


def load_balanced_filepaths(
    dataset_dir: Path,
    balance_classes: bool = True,
    seed: int = SEED,
):
    subfolders = {sub.name.lower(): sub for sub in dataset_dir.iterdir() if sub.is_dir()}
    normal_paths = sorted(
        str(p) for p in subfolders["normal"].iterdir() if p.suffix.lower() in VALID_EXTENSIONS
    )
    tb_paths = sorted(
        str(p) for p in subfolders["tuberculosis"].iterdir() if p.suffix.lower() in VALID_EXTENSIONS
    )

    normal_paths, norm_dupes = _deduplicate_paths(normal_paths)
    tb_paths, tb_dupes = _deduplicate_paths(tb_paths)
    print(f"Removed exact duplicates -> Normal: {norm_dupes}, TB: {tb_dupes}")
    print(f"Unique counts -> Normal: {len(normal_paths)}, Tuberculosis: {len(tb_paths)}")

    if balance_classes:
        rng = np.random.default_rng(seed)
        min_count = min(len(normal_paths), len(tb_paths))
        normal_paths = rng.choice(normal_paths, size=min_count, replace=False).tolist()
        tb_paths = rng.choice(tb_paths, size=min_count, replace=False).tolist()
        print(f"Balanced counts -> Normal: {len(normal_paths)}, Tuberculosis: {len(tb_paths)}")

    filepaths = np.array(normal_paths + tb_paths)
    labels = np.array([0] * len(normal_paths) + [1] * len(tb_paths), dtype=np.int32)
    return filepaths, labels


def _decode_crop_and_normalize(img_bytes, img_size: int) -> tf.Tensor:
    # 1. Decode as grayscale to remove blue/RGB color-cast shortcuts
    img = tf.image.decode_image(img_bytes, channels=1, expand_animations=False)
    img = tf.cast(img, tf.float32)

    # 2. Crop outer borders, corner markers, and bottom redaction boxes
    shape = tf.shape(img)
    h, w = shape[0], shape[1]
    y0 = tf.cast(tf.round(tf.cast(h, tf.float32) * CROP_TOP), tf.int32)
    y1 = tf.cast(tf.round(tf.cast(h, tf.float32) * CROP_BOTTOM), tf.int32)
    x0 = tf.cast(tf.round(tf.cast(w, tf.float32) * CROP_LEFT), tf.int32)
    x1 = tf.cast(tf.round(tf.cast(w, tf.float32) * CROP_RIGHT), tf.int32)
    img = img[y0:y1, x0:x1, :]

    img = tf.image.resize(img, [img_size, img_size])

    # 3. Per-image z-score normalization scaled back to [0, 255]
    mean = tf.reduce_mean(img)
    std = tf.math.reduce_std(img)
    img = (img - mean) / (std + 1e-6)
    img = tf.clip_by_value(img, -2.5, 2.5)
    img = (img + 2.5) / 5.0 * 255.0

    # 4. Repeat grayscale across 3 channels for DenseNet-121
    img = tf.image.grayscale_to_rgb(img)
    img.set_shape([img_size, img_size, 3])
    return img


def _build_augmentation_layer():
    return tf.keras.Sequential(
        [
            layers.RandomRotation(factor=0.04, fill_mode="nearest"),
            layers.RandomZoom(height_factor=0.08, width_factor=0.08, fill_mode="nearest"),
            layers.RandomTranslation(height_factor=0.05, width_factor=0.05, fill_mode="nearest"),
            layers.RandomContrast(factor=0.10),
        ],
        name="cxr_augmentation",
    )


def _make_tf_dataset(
    filepaths: np.ndarray,
    labels: np.ndarray,
    img_size: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    augmenter = _build_augmentation_layer() if training else None

    def load_image(path, label):
        img_bytes = tf.io.read_file(path)
        return _decode_crop_and_normalize(img_bytes, img_size), label

    def apply_augment_and_preprocess(images, batch_labels):
        if training and augmenter is not None:
            images = augmenter(images, training=True)
            images = tf.clip_by_value(images, 0.0, 255.0)
        images = preprocess_input(images)
        return images, batch_labels

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(filepaths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.map(apply_augment_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def get_datasets(
    raw_path: str = RAW_DATASET_PATH,
    img_size: int = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    balance_classes: bool = True,  # Set False to train on all 4,197 images with class weights
    seed: int = SEED,
):
    dataset_dir = resolve_dataset_dir(raw_path)
    filepaths, labels = load_balanced_filepaths(
        dataset_dir, balance_classes=balance_classes, seed=seed
    )

    from sklearn.model_selection import train_test_split

    X_train, X_temp, y_train, y_temp = train_test_split(
        filepaths, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    print(f"Splits -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    train_ds = _make_tf_dataset(X_train, y_train, img_size, batch_size, training=True, seed=seed)
    val_ds = _make_tf_dataset(X_val, y_val, img_size, batch_size, training=False, seed=seed)
    test_ds = _make_tf_dataset(X_test, y_test, img_size, batch_size, training=False, seed=seed)

    split_info = {
        "train_paths": X_train,
        "val_paths": X_val,
        "test_paths": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
    counts = np.bincount(y_train)
    split_info["class_weight"] = {i: len(y_train) / (2 * c) for i, c in enumerate(counts)}
    return train_ds, val_ds, test_ds, split_info


def preprocess_single_image(image_source, img_size: int = IMG_SIZE):
    if isinstance(image_source, (str, Path)):
        img_bytes = tf.io.read_file(str(image_source))
    else:
        img_bytes = tf.convert_to_tensor(image_source, dtype=tf.string)

    cleaned = _decode_crop_and_normalize(img_bytes, img_size)
    display_img = tf.cast(tf.clip_by_value(cleaned, 0.0, 255.0), tf.uint8).numpy()
    model_input = tf.expand_dims(preprocess_input(cleaned), axis=0)
    return display_img, model_input


if __name__ == "__main__":
    get_datasets()
