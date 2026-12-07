"""
Live webcam demo (OpenCV window). Press 'q' to quit.

    python app/webcam_demo.py --model mobilenetv2
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
from PIL import Image

import config
from predict import load_model, predict_pil

PREDICT_EVERY_N_FRAMES = 5   # predicting every frame is slow on a CPU


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mobilenetv2", choices=config.MODEL_NAMES)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    model = load_model(args.model)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Try --camera 1")

    frame_count = 0
    text, color = "Show an item to the camera", (255, 255, 255)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_count % PREDICT_EVERY_N_FRAMES == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = predict_pil(model, Image.fromarray(rgb))
            if result["confidence"] >= config.CONF_THRESHOLD:
                text = f"{result['label']} ({result['confidence']:.0%}) -> {result['bin']}"
                color = (0, 200, 0)
            else:
                text, color = "Uncertain", (0, 165, 255)
        frame_count += 1

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Smart Waste Segregation (press q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
