"""
Data loading utilities.
All images are returned as float32 in the 0-255 range; each model
does its own preprocessing internally (see model.py).
"""

import os

import numpy as np
import tensorflow as tf

import config

AUTOTUNE = tf.data.AUTOTUNE


def get_train_dataset(batch_size=config.BATCH_SIZE):
    """Shuffled training set read straight from data/processed/train."""
    return tf.keras.utils.image_dataset_from_directory(
        str(config.TRAIN_DIR),
        labels="inferred",
        label_mode="int",
        class_names=config.CLASS_NAMES,
        image_size=config.IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=config.SEED,
    ).prefetch(AUTOTUNE)


def load_eval_dataset(data_dir, batch_size=config.BATCH_SIZE):
    """
    Un-shuffled dataset for validation / test / custom photos.
    Works even if some class folders are missing (useful for data/custom_test).
    Returns (tf.data.Dataset, numpy array of true labels in the same order).
    """
    paths, labels = [], []
    for idx, cls in enumerate(config.CLASS_NAMES):
        folder = os.path.join(str(data_dir), cls)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(config.IMG_EXTS):
                paths.append(os.path.join(folder, fname))
                labels.append(idx)

    if not paths:
        raise SystemExit(f"No images found in {data_dir}. Expected <class_name>/<image> layout.")

    def _load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, config.IMG_SIZE)
        return img, label

    ds = (tf.data.Dataset.from_tensor_slices((paths, labels))
          .map(_load, num_parallel_calls=AUTOTUNE)
          .batch(batch_size)
          .prefetch(AUTOTUNE))
    return ds, np.array(labels)


def get_class_weights():
    """'Balanced' class weights from the training folder (helps the small 'trash' class)."""
    counts = []
    for cls in config.CLASS_NAMES:
        folder = config.TRAIN_DIR / cls
        counts.append(len([f for f in os.listdir(folder) if f.lower().endswith(config.IMG_EXTS)]))
    counts = np.array(counts, dtype=np.float64)
    weights = counts.sum() / (len(counts) * counts)
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    print("Class weights:", {config.CLASS_NAMES[i]: round(w, 2) for i, w in class_weight.items()})
    return class_weight
