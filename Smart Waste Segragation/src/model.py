"""
Model builders.

Every model takes RAW images (0-255) as input. Augmentation and preprocessing
are built INTO the model, so prediction, the app, and TFLite all work with
the same simple input and cannot get out of sync.

Models:
    baseline        small CNN trained from scratch (your benchmark)
    mobilenetv2     light, fast, good for Raspberry Pi / mobile
    resnet50v2      heavier, usually more accurate
    efficientnetb0  good accuracy/size trade-off
"""

import tensorflow as tf
from tensorflow.keras import layers

import config

INPUT_SHAPE = config.IMG_SIZE + (3,)


def _augmentation():
    # Only active during training; identity at inference time.
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2),
    ], name="augmentation")


def build_baseline():
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = _augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="baseline"), None


# name -> (constructor, needs [-1, 1] scaling?)
# EfficientNetB0 already contains its own preprocessing and expects 0-255 input.
_BACKBONES = {
    "mobilenetv2": (tf.keras.applications.MobileNetV2, True),
    "resnet50v2": (tf.keras.applications.ResNet50V2, True),
    "efficientnetb0": (tf.keras.applications.EfficientNetB0, False),
}


def build_transfer(name):
    constructor, scale_to_minus1_1 = _BACKBONES[name]
    base = constructor(include_top=False, weights="imagenet", input_shape=INPUT_SHAPE)
    base.trainable = False  # phase 1: only the new head learns

    inputs = layers.Input(shape=INPUT_SHAPE)
    x = _augmentation()(inputs)
    if scale_to_minus1_1:
        x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name=name), base


def build_model(name):
    """Returns (model, base_model_or_None)."""
    if name == "baseline":
        return build_baseline()
    if name in _BACKBONES:
        return build_transfer(name)
    raise ValueError(f"Unknown model '{name}'. Choose from {config.MODEL_NAMES}")


def unfreeze_top_layers(base, n_layers):
    """Phase 2: unfreeze the last n layers of the base, but keep BatchNorm frozen."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
