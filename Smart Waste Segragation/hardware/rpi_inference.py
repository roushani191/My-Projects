"""
OPTIONAL hardware demo for Raspberry Pi: camera -> TFLite model -> servo flap.

On the Pi:
    pip install tflite-runtime opencv-python gpiozero numpy
Copy models/mobilenetv2.tflite and models/labels.txt to the Pi, then:
    python hardware/rpi_inference.py

Wiring: servo signal wire on GPIO 17 (plus 5V and GND from a suitable supply).
Flap angle -45 = recyclable bin, +45 = general waste bin, 0 = rest position.
"""

import time
from pathlib import Path

import cv2
import numpy as np
from gpiozero import AngularServo

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:                       # fallback when full TensorFlow is installed
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "mobilenetv2.tflite"
LABELS_PATH = ROOT / "models" / "labels.txt"

CONF_THRESHOLD = 0.70    # minimum confidence to act
STABLE_FRAMES = 3        # same prediction this many times in a row before moving the flap
RECYCLABLE = {"cardboard", "glass", "metal", "paper", "plastic"}
SERVO_PIN = 17

servo = AngularServo(SERVO_PIN, min_angle=-90, max_angle=90)


def drop(label):
    angle = -45 if label in RECYCLABLE else 45
    print(f"Sorting '{label}' -> angle {angle}")
    servo.angle = angle
    time.sleep(1.5)
    servo.angle = 0
    time.sleep(1.0)


def main():
    labels = LABELS_PATH.read_text().splitlines()
    interpreter = Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    width, height = int(inp["shape"][2]), int(inp["shape"][1])

    cap = cv2.VideoCapture(0)
    servo.angle = 0
    streak_label, streak = None, 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            rgb = cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2RGB)
            x = rgb.astype(np.float32)[None, ...]          # raw 0-255, model preprocesses itself
            interpreter.set_tensor(inp["index"], x)
            interpreter.invoke()
            probs = interpreter.get_tensor(out["index"])[0]

            idx = int(np.argmax(probs))
            label, conf = labels[idx], float(probs[idx])

            if conf >= CONF_THRESHOLD and label == streak_label:
                streak += 1
            elif conf >= CONF_THRESHOLD:
                streak_label, streak = label, 1
            else:
                streak_label, streak = None, 0

            if streak >= STABLE_FRAMES:
                drop(streak_label)
                streak_label, streak = None, 0

            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        servo.angle = 0


if __name__ == "__main__":
    main()
