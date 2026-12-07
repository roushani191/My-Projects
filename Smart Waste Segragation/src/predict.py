"""
Single-image prediction. Also imported by the Streamlit app and webcam demo.

    python src/predict.py path/to/image.jpg --model mobilenetv2
"""

import argparse

import numpy as np
import tensorflow as tf
from PIL import Image

import config


def load_model(name="mobilenetv2"):
    path = config.model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python src/train.py --model {name}")
    return tf.keras.models.load_model(path)


def predict_pil(model, pil_image):
    """Takes a PIL image, returns label, confidence, bin advice and all class probabilities."""
    img = pil_image.convert("RGB").resize(config.IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)[None, ...]   # raw 0-255, model preprocesses internally
    probs = model.predict(arr, verbose=0)[0]

    idx = int(np.argmax(probs))
    label = config.CLASS_NAMES[idx]
    confidence = float(probs[idx])
    bin_advice = config.BIN_MAP[label] if confidence >= config.CONF_THRESHOLD else "Uncertain - please re-scan"

    return {"label": label, "confidence": confidence, "bin": bin_advice, "probs": probs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="mobilenetv2", choices=config.MODEL_NAMES)
    args = parser.parse_args()

    model = load_model(args.model)
    result = predict_pil(model, Image.open(args.image))

    print(f"Prediction : {result['label']} ({result['confidence']:.1%})")
    print(f"Bin        : {result['bin']}")
    print("Top 3:")
    for i in np.argsort(result["probs"])[::-1][:3]:
        print(f"  {config.CLASS_NAMES[i]:<10} {result['probs'][i]:.1%}")


if __name__ == "__main__":
    main()
