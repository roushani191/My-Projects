"""
Step 7: convert a trained model to TensorFlow Lite (for Raspberry Pi / mobile).

    python src/export_tflite.py --model mobilenetv2

Outputs: models/<name>.tflite, models/labels.txt
"""

import argparse

import numpy as np
import tensorflow as tf

import config
from data_loader import load_eval_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mobilenetv2", choices=config.MODEL_NAMES)
    args = parser.parse_args()

    model = tf.keras.models.load_model(config.model_path(args.model))

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range quantization
    tflite_bytes = converter.convert()

    out_path = config.MODELS_DIR / f"{args.model}.tflite"
    out_path.write_bytes(tflite_bytes)
    (config.MODELS_DIR / "labels.txt").write_text("\n".join(config.CLASS_NAMES))
    print(f"Saved {out_path} ({len(tflite_bytes) / 1e6:.1f} MB)")

    # Sanity check: the TFLite model should agree with the Keras model
    ds, y_true = load_eval_dataset(config.TEST_DIR)
    images, _ = next(iter(ds))
    interpreter = tf.lite.Interpreter(model_path=str(out_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    n = min(16, len(images))
    agree = 0
    for i in range(n):
        x = images[i:i + 1].numpy().astype(np.float32)
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        tflite_pred = int(np.argmax(interpreter.get_tensor(out["index"])[0]))
        keras_pred = int(np.argmax(model.predict(x, verbose=0)[0]))
        agree += tflite_pred == keras_pred
    print(f"Keras vs TFLite agreement on {n} test images: {agree}/{n}")


if __name__ == "__main__":
    main()
